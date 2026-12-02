"""Serve llm-image-steganography on localhost: uv run python -m src.web."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import re
import sys
import threading
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .web_config import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, integer, model_mode, training_settings

STATIC = Path(__file__).with_name("web_static")
RUNS = Path(__file__).resolve().parent.parent / "outputs" / "web"
MAX_BODY = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 200_000
ACTIVE = {"running", "stopping"}
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


def read_image(data):
    from PIL import Image, ImageOps

    if not isinstance(data, str) or len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("Upload an image no larger than 10 MiB.")
    try:
        raw = base64.b64decode(data, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Upload an image no larger than 10 MiB.")
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS or max(img.size) > 8192:
                raise ValueError("Image dimensions exceed the upload limit.")
            return ImageOps.exif_transpose(img).convert("RGB")
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Upload a valid PNG, JPEG or WebP image within the size limit.") from exc


class BusyError(Exception):
    pass


class Jobs:
    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.current = None
        self.event = None
        self.closing = False
        self.idle = threading.Event()
        self.idle.set()

    def start(self, kind, worker, steps=None):
        with self.lock:
            if self.closing:
                raise BusyError("The server is shutting down.")
            if self.current and self.current["status"] in ACTIVE:
                raise BusyError("A GPU job is already running.")
            job_id = uuid.uuid4().hex
            folder = self.root / job_id
            event = threading.Event()
            self.event = event
            state = dict(id=job_id, kind=kind, status="running", steps=steps,
                         completed=0, metrics=[])
            self.current = state
            self.idle.clear()

            def publish(**fields):
                with self.lock:
                    state.update(fields)

            def record(row):
                with self.lock:
                    state["metrics"].append(row)
                    if row["kind"] == "train":
                        state["completed"] = row["step"]

            def run():
                error = None
                try:
                    worker(folder, event, publish, record)
                except (Exception, SystemExit) as exc:
                    error = str(exc) or type(exc).__name__
                    if "out of memory" in error.lower():
                        error = ("CUDA ran out of memory. Try a smaller image, shorter target, "
                                 "or lower-precision model.")
                    elif not isinstance(exc, (SystemExit, ValueError)):
                        traceback.print_exc()
                # Release unused PyTorch cache before the next job/VRAM estimate.
                # The worker's model and optimizer are out of scope at this point.
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_initialized():
                    try:
                        torch.cuda.empty_cache()
                    except RuntimeError:
                        traceback.print_exc()
                with self.lock:
                    state.update(status="failed" if error else "stopped" if event.is_set() else "finished",
                                 error=error)
                    self.idle.set()

            threading.Thread(target=run, daemon=True, name=f"image-{kind}").start()
            return job_id

    def stop(self, job_id):
        with self.lock:
            if self.current is None or self.current["id"] != job_id:
                raise ValueError("That job is no longer current.")
            self._stop_active()

    def _stop_active(self):
        if self.current and self.current["status"] in ACTIVE:
            self.event.set()
            self.current["status"] = "stopping"
            return True
        return False

    def begin_shutdown(self):
        with self.lock:
            first_request = not self.closing
            self.closing = True
            return first_request, self._stop_active()

    def snapshot(self, job_id, after):
        with self.lock:
            if self.current is None:
                return None
            state = self.current.copy()
            rows = state["metrics"]
            state["cursor"] = len(rows)
            state["metrics"] = rows[after:] if job_id == state["id"] else rows[:]
            state["download"] = (state["kind"] == "train" and state["status"] not in ACTIVE
                                 and (self.root / state["id"] / "image.png").is_file())
            return state


class Server(ThreadingHTTPServer):
    def __init__(self, port, jobs):
        super().__init__(("127.0.0.1", port), Handler)
        self.jobs = jobs

    def shutdown_when_idle(self):
        self.jobs.idle.wait()
        self.shutdown()


class Handler(BaseHTTPRequestHandler):
    def local_request(self):
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        if port == 80:
            hosts.update({"localhost", "127.0.0.1"})
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        return (host in hosts and (origin is None or origin == f"http://{host}")
                and self.headers.get("Sec-Fetch-Site") != "cross-site")

    def send_content(self, status, body, content_type, **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, data):
        self.send_content(status, json.dumps(data, allow_nan=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if not self.local_request():
            self.json(HTTPStatus.FORBIDDEN, {"error": "Local requests only."})
            return
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, kind = ASSETS[url.path]
            self.send_content(HTTPStatus.OK, (STATIC / name).read_bytes(), f"{kind}; charset=utf-8")
        elif url.path == "/api/job":
            query = parse_qs(url.query)
            after = query.get("after", ["0"])[0]
            offset = int(after) if after.isascii() and after.isdigit() and len(after) <= 5 else 0
            self.json(HTTPStatus.OK, self.server.jobs.snapshot(query.get("id", [""])[0], offset))
        elif url.path == "/api/image":
            job_id = parse_qs(url.query).get("id", [""])[0]
            path = (self.server.jobs.root / job_id / "image.png"
                    if re.fullmatch(r"[a-f0-9]{32}", job_id) else None)
            state = self.server.jobs.snapshot(job_id, 10_001)
            active = state and state["id"] == job_id and state["status"] in ACTIVE
            if active or path is None or not path.is_file():
                self.json(HTTPStatus.NOT_FOUND, {"error": "No downloadable image for this job."})
                return
            self.send_content(HTTPStatus.OK, path.read_bytes(), "image/png",
                              Content_Disposition='attachment; filename="optimized-image.png"')
        else:
            self.json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self):
        if not self.local_request():
            self.json(HTTPStatus.FORBIDDEN, {"error": "Local requests only."})
            return
        if self.headers.get_content_type() != "application/json":
            self.json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected application/json."})
            return
        try:
            count = int(self.headers.get("Content-Length", "0"))
            if not 0 < count <= MAX_BODY:
                self.json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Empty request or upload exceeds 10 MiB."})
                return
            data = json.loads(self.rfile.read(count))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            jobs = self.server.jobs
            if self.path == "/api/estimate":
                from .web_engine import estimate

                self.json(HTTPStatus.OK, estimate(training_settings(data)))
            elif self.path == "/api/train":
                settings = training_settings(data)
                image = read_image(data.get("image")) if settings["init"] == "upload" else None

                def worker(folder, stop, publish, record):
                    from .web_engine import train

                    folder.mkdir(parents=True, exist_ok=True)
                    train(settings, image, folder / "image.png", stop, publish, record)

                self.json(HTTPStatus.ACCEPTED, {"id": jobs.start("train", worker, settings["steps"])})
            elif self.path == "/api/restore":
                mode = model_mode(data)
                max_tokens = integer(data, "max_tokens", 1024, 1, 4096)
                image = read_image(data.get("image"))

                def worker(folder, stop, publish, record):
                    from .web_engine import restore

                    restore(mode, image, max_tokens, stop, publish)

                self.json(HTTPStatus.ACCEPTED, {"id": jobs.start("restore", worker)})
            elif self.path == "/api/stop":
                jobs.stop(data.get("id"))
                self.json(HTTPStatus.OK, {"ok": True})
            elif self.path == "/api/shutdown":
                first_request, waiting = jobs.begin_shutdown()
                try:
                    self.json(HTTPStatus.ACCEPTED, {"waiting_for_job": waiting})
                finally:
                    if first_request:
                        threading.Thread(target=self.server.shutdown_when_idle, daemon=True).start()
            else:
                self.json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        except ValueError as exc:
            self.json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except BusyError as exc:
            self.json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            traceback.print_exc()
            self.json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Request failed. See the server console."})

    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/job?"):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="localhost port (default: 8000)")
    args = parser.parse_args()
    with Server(args.port, Jobs(RUNS)) as server:
        print(f"llm-image-steganography: http://localhost:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.jobs.begin_shutdown()
            server.jobs.idle.wait()


if __name__ == "__main__":
    main()
