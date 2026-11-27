"""Local web server for the ClaimLens "Eye" interface (v2 extension). Standard library only.

STATUS: Prototype (unit-tested offline with a fake investigation; not yet used with live APIs).

Serves the single-page interface in web/ and a small JSON API around investigation.investigate():

  GET    /api/health              which keys / sources are configured (never the keys themselves)
  POST   /api/investigate         {"input": "<text or URL>", "max_rounds": 3} -> {"job_id": ...}
  GET    /api/jobs/<id>?since=N   status + the events after N (the interface polls this)
  POST   /api/jobs/<id>/cancel    stop a queued / running investigation
  GET    /api/history             saved investigations (newest first)
  GET    /api/history/<id>        one saved investigation (all events, replayable)
  DELETE /api/history/<id>
  GET    /api/demo                a recorded SAMPLE run (web/demo.json), clearly marked as demo data

Run:  python server.py            then open http://127.0.0.1:8765
      python server.py --open --port 9000

Safety: it listens on 127.0.0.1 only (config.SERVER_HOST), checks the Host and Origin headers so
another web page cannot drive it, limits request size, and runs one investigation at a time.
Investigations never decide anything here: this file only schedules investigation.investigate()
and relays its events (plus globe data from modules/geo.py).
"""
from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import config
import investigation
from modules import geo, llm_client, news_sources
from modules.article_fetcher import ArticleFetchError

logger = logging.getLogger(__name__)

ID_RE = re.compile(r"^[0-9a-f]{8,32}$")
JOB_RUN_LOCK = threading.Semaphore(1)  # one investigation at a time (models, rate limits)


class Cancelled(BaseException):
    """Raised inside the event listener to stop an investigation. Not an Exception on purpose:
    investigation.py swallows listener *Exceptions*, and this must get through."""


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
class Job:
    """One investigation run: its events so far and its status."""

    def __init__(self, text: str, max_rounds: int) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.text = text
        self.max_rounds = max_rounds
        self.status = "queued"  # queued | running | done | error | cancelled
        self.error: str | None = None
        self.events: list[dict[str, Any]] = []
        self.created = time.time()
        self.cancel_requested = False
        self.lock = threading.Lock()

    def add(self, event: dict[str, Any]) -> None:
        with self.lock:
            event["seq"] = len(self.events)
            event["t"] = round(time.time() - self.created, 2)
            self.events.append(event)

    def snapshot(self, since: int) -> dict[str, Any]:
        with self.lock:
            return {"job_id": self.id, "status": self.status, "error": self.error,
                    "events": self.events[since:], "next": len(self.events)}


class JobStore:
    """In-memory jobs, newest kept; finished jobs beyond the limit are dropped."""

    def __init__(self, limit: int = config.WEB_MAX_JOBS_IN_MEMORY) -> None:
        self.limit = limit
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def add(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.id] = job
            finished = [j for j in self.jobs.values() if j.status in ("done", "error", "cancelled")]
            excess = max(0, len(self.jobs) - self.limit)
            for old in sorted(finished, key=lambda j: j.created)[:excess]:
                self.jobs.pop(old.id, None)

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)


# --------------------------------------------------------------------------- #
# history on disk (data/history/<id>.json + index.json)
# --------------------------------------------------------------------------- #
class History:
    """Saved finished investigations. All file access is guarded by one lock."""

    def __init__(self, directory: Path | None = None, limit: int | None = None) -> None:
        self.dir = directory or config.HISTORY_DIR
        self.limit = limit or config.WEB_HISTORY_LIMIT
        self.lock = threading.Lock()

    def _index_path(self) -> Path:
        return self.dir / "index.json"

    def _read_index(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self._index_path().read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return self._rebuild_index()

    def _rebuild_index(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in self.dir.glob("*.json"):
            if path.name == "index.json":
                continue
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                out.append(rec["summary"])
            except (OSError, ValueError, KeyError):
                logger.warning("skipping unreadable history file %s", path.name)
        return sorted(out, key=lambda s: s.get("created", ""), reverse=True)

    def _write_index(self, index: list[dict[str, Any]]) -> None:
        tmp = self._index_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(index), encoding="utf-8")
        tmp.replace(self._index_path())

    def save(self, job: Job, result: dict[str, Any]) -> dict[str, Any]:
        score = result.get("article_score", {})
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        summary = {"id": job.id, "created": created,
                   "input": job.text[:200], "status": score.get("status"),
                   "supported_percent": score.get("supported_percent"),
                   "verdict": result.get("final", {}).get("final_verdict"),
                   "claims": score.get("total_claims"), "rounds": len(result.get("rounds", []))}
        record = {"summary": summary, "input": job.text, "events": job.events}
        with self.lock:
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                (self.dir / f"{job.id}.json").write_text(json.dumps(record), encoding="utf-8")
                index = [s for s in self._read_index() if s.get("id") != job.id]
                index.insert(0, summary)
                for old in index[self.limit:]:
                    (self.dir / f"{old['id']}.json").unlink(missing_ok=True)
                self._write_index(index[: self.limit])
            except OSError as exc:
                logger.warning("could not save history for %s: %s", job.id, exc)
        return summary

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            return self._read_index()

    def get(self, hid: str) -> dict[str, Any] | None:
        if not ID_RE.match(hid):
            return None
        try:
            return json.loads((self.dir / f"{hid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def delete(self, hid: str) -> bool:
        if not ID_RE.match(hid):
            return False
        with self.lock:
            path = self.dir / f"{hid}.json"
            existed = path.exists()
            path.unlink(missing_ok=True)
            try:
                self._write_index([s for s in self._read_index() if s.get("id") != hid])
            except OSError as exc:
                logger.warning("could not update history index: %s", exc)
            return existed


# --------------------------------------------------------------------------- #
# running an investigation
# --------------------------------------------------------------------------- #
def decorate(event: dict[str, Any]) -> dict[str, Any]:
    """Attach globe data to the events that carry sources / the final result."""
    try:
        if event["type"] == "evidence":
            event["points"] = geo.source_points(event.get("docs", []))
        elif event["type"] == "done":
            event["globe"] = geo.build_globe(event["result"])
    except Exception as exc:  # display data must never break an investigation
        logger.warning("could not build globe data: %s", exc)
    return event


def run_job(job: Job, history: History,
            investigate: Any = None) -> None:
    """Worker thread: wait for the single run slot, investigate, record events, save history."""
    investigate = investigate or investigation.investigate
    with JOB_RUN_LOCK:
        if job.cancel_requested:
            job.status = "cancelled"
            return
        job.status = "running"

        def on_event(event: dict[str, Any]) -> None:
            if job.cancel_requested:
                raise Cancelled()
            job.add(decorate(event))

        try:
            result = investigate(job.text, max_rounds=job.max_rounds, on_event=on_event)
            job.status = "done"
            done = next((e for e in reversed(job.events) if e["type"] == "done"), None)
            history.save(job, done["result"] if done else investigation.to_dict(result))
        except Cancelled:
            job.status = "cancelled"
            job.add({"type": "cancelled"})
        except ArticleFetchError as exc:
            job.error = str(exc)
            job.status = "error"
            job.add({"type": "error", "message": job.error})
        except Exception:  # noqa: BLE001 - report, never crash the server thread
            logger.exception("investigation %s failed", job.id)
            job.error = "The investigation failed unexpectedly. See the server log for details."
            job.status = "error"
            job.add({"type": "error", "message": job.error})


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def health() -> dict[str, Any]:
    """What is configured. Never includes secret values."""
    news_ok = config.NEWS_SOURCES_ENABLED and (config.GDELT_ENABLED or config.RSS_ENABLED)
    try:
        feeds = len(news_sources.load_feed_list())
    except Exception:  # noqa: BLE001
        feeds = 0
    return {
        "version": "2.0",
        "llm_configured": llm_client.is_configured(), "llm_model": config.LLM_MODEL or None,
        "tavily": bool(config.TAVILY_API_KEY), "factcheck": bool(config.GOOGLE_FACTCHECK_API_KEY),
        "news_sources": bool(config.NEWS_SOURCES_ENABLED),
        "gdelt": bool(config.NEWS_SOURCES_ENABLED and config.GDELT_ENABLED),
        "rss": bool(config.NEWS_SOURCES_ENABLED and config.RSS_ENABLED), "rss_feeds": feeds,
        "search_ready": bool(config.TAVILY_API_KEY or config.GOOGLE_FACTCHECK_API_KEY or news_ok),
        "max_rounds_default": config.INVESTIGATION_MAX_ROUNDS,
        "max_rounds_limit": config.WEB_MAX_ROUNDS,
        "threshold_percent": round(config.ARTICLE_PASS_THRESHOLD * 100, 1),
        "max_input_chars": config.WEB_MAX_INPUT_CHARS,
    }


def clean_host(value: str) -> str:
    """'localhost:8765' -> 'localhost'; '[::1]:8765' -> '::1'."""
    value = (value or "").strip().lower()
    if value.startswith("["):
        return value[1:].split("]")[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def make_handler(store: JobStore, history: History, web_dir: Path,
                 investigate: Any = None) -> type[BaseHTTPRequestHandler]:
    """Build the request handler class bound to one store / history / web directory."""
    allowed_hosts = {"localhost", "127.0.0.1", "::1", config.SERVER_HOST.lower()}

    class Handler(BaseHTTPRequestHandler):
        server_version = "ClaimLensEye/2.0"

        # ----- plumbing -----
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                logger.debug("client went away")

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        def _guard(self) -> bool:
            """Reject requests whose Host / Origin is not this machine (DNS-rebinding, CSRF)."""
            if clean_host(self.headers.get("Host", "")) not in allowed_hosts:
                self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header.")
                return False
            origin = self.headers.get("Origin")
            if origin and clean_host(urlsplit(origin).netloc) not in allowed_hosts:
                self._error(HTTPStatus.FORBIDDEN, "Cross-origin requests are not allowed.")
                return False
            return True

        def _body(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > config.SERVER_MAX_BODY_BYTES:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body too large.")
                return None
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "Body must be JSON.")
                return None
            if not isinstance(data, dict):
                self._error(HTTPStatus.BAD_REQUEST, "Body must be a JSON object.")
                return None
            return data

        # ----- static files -----
        def _static(self, path: str) -> None:
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (web_dir / rel).resolve()
            try:
                target.relative_to(web_dir.resolve())
            except ValueError:
                self._error(HTTPStatus.NOT_FOUND, "Not found.")
                return
            if not target.is_file():
                self._error(HTTPStatus.NOT_FOUND, "Not found.")
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(HTTPStatus.OK, target.read_bytes(), ctype)

        # ----- routes -----
        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if not self._guard():
                return
            url = urlsplit(self.path)
            path = url.path
            if path == "/api/health":
                self._json(200, health())
            elif path == "/api/history":
                self._json(200, {"items": history.list()})
            elif path.startswith("/api/history/"):
                rec = history.get(path.rsplit("/", 1)[-1])
                self._json(200, rec) if rec else self._error(404, "No such saved investigation.")
            elif path == "/api/demo":
                demo = web_dir / "demo.json"
                if demo.is_file():
                    self._send(200, demo.read_bytes(), "application/json; charset=utf-8")
                else:
                    self._error(404, "No demo recording (run scripts/make_demo_recording.py).")
            elif path.startswith("/api/jobs/"):
                job = store.get(path.rsplit("/", 1)[-1])
                if job is None:
                    self._error(404, "No such job.")
                    return
                try:
                    since = max(0, int(parse_qs(url.query).get("since", ["0"])[0]))
                except ValueError:
                    since = 0
                self._json(200, job.snapshot(since))
            elif path.startswith("/api/"):
                self._error(404, "Unknown API route.")
            else:
                self._static(path)

        def do_POST(self) -> None:  # noqa: N802
            if not self._guard():
                return
            path = urlsplit(self.path).path
            if path == "/api/investigate":
                data = self._body()
                if data is None:
                    return
                text = str(data.get("input", "")).strip()
                if not text:
                    self._error(400, "Paste an article or a URL first.")
                    return
                if len(text) > config.WEB_MAX_INPUT_CHARS:
                    self._error(
                        400, f"Input is longer than {config.WEB_MAX_INPUT_CHARS} characters.")
                    return
                try:
                    rounds = int(data.get("max_rounds", config.INVESTIGATION_MAX_ROUNDS))
                except (TypeError, ValueError):
                    rounds = config.INVESTIGATION_MAX_ROUNDS
                rounds = max(1, min(config.WEB_MAX_ROUNDS, rounds))
                job = Job(text, rounds)
                store.add(job)
                threading.Thread(target=run_job, args=(job, history, investigate),
                                 daemon=True, name=f"job-{job.id}").start()
                self._json(202, {"job_id": job.id, "max_rounds": rounds})
            elif re.fullmatch(r"/api/jobs/[0-9a-f]+/cancel", path):
                job = store.get(path.split("/")[3])
                if job is None:
                    self._error(404, "No such job.")
                    return
                job.cancel_requested = True
                if job.status == "queued":
                    job.status = "cancelled"
                self._json(200, {"job_id": job.id, "status": job.status})
            else:
                self._error(404, "Unknown API route.")

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._guard():
                return
            path = urlsplit(self.path).path
            if path.startswith("/api/history/") and history.delete(path.rsplit("/", 1)[-1]):
                self._json(200, {"deleted": True})
            else:
                self._error(404, "No such saved investigation.")

    return Handler


def create_server(host: str, port: int, *, store: JobStore | None = None,
                  history: History | None = None, web_dir: Path | None = None,
                  investigate: Any = None) -> ThreadingHTTPServer:
    """Build (but do not start) the HTTP server. port=0 picks a free port (used by tests)."""
    handler = make_handler(store or JobStore(), history or History(), web_dir or config.WEB_DIR,
                           investigate)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="ClaimLens Eye web interface")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    args = parser.parse_args(argv)
    config.setup_logging()
    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"ClaimLens Eye running at {url}  (Ctrl+C to stop)")  # noqa: T201
    h = health()
    if not h["search_ready"]:
        print("Note: no search source is enabled, so every claim will stay UNVERIFIED. "  # noqa: T201
              "Fill in .env (see .env.example).")
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")  # noqa: T201
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
