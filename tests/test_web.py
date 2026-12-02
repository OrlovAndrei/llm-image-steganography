import base64
import io
import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from src.web import Jobs, Server, read_image
from src.web_config import memory_budget, training_settings


class ConfigTests(unittest.TestCase):
    def test_settings_preserve_whitespace_and_validate_limits(self):
        settings = training_settings({"target": " text\n\n ", "size": 1024, "steps": 1, "max_delta": 7})
        self.assertEqual(settings["target"], " text\n\n ")
        self.assertEqual(settings["warmup"], 1)
        for options in ({"size": 768}, {"lr": float("nan")}, {"max_delta": 256},
                        {"mode": "unknown"}, {"steps": True}, {"steps": 1, "warmup": 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                training_settings({"target": "text", **options})

    def test_estimate_grows_with_resolution_and_tokens(self):
        small = memory_budget("8bit", 256, 256, 200)
        self.assertLess(small[0], small[1])
        self.assertGreater(memory_budget("8bit", 1024, 4096, 200)[0], small[0])
        self.assertGreater(memory_budget("8bit", 256, 256, 1000)[0], small[0])

    def test_upload(self):
        with io.BytesIO() as content:
            Image.new("L", (3, 5)).save(content, "PNG")
            image = read_image(base64.b64encode(content.getvalue()).decode())
        self.assertEqual((image.mode, image.size), ("RGB", (3, 5)))
        with self.assertRaises(ValueError):
            read_image("invalid!")


class ServerTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.jobs = Jobs(Path(root))
        self.server = self.enterContext(Server(0, self.jobs))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, path, data=None, **headers):
        body = None if data is None else json.dumps(data).encode()
        request = Request(self.url + path, data=body, headers={"Content-Type": "application/json", **headers})
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            body = response.read()
            if response.headers.get_content_type() == "application/json":
                body = json.loads(body)
            return response.status, body

    def test_static_assets_and_request_validation(self):
        for path in ("/", "/app.js", "/style.css"):
            self.assertEqual(self.request(path)[0], 200)
        self.assertEqual(self.request("/api/job"), (200, None))
        self.assertEqual(self.request("/api/train", {"target": ""})[0], 400)
        self.assertEqual(self.request("/api/restore", {"image": "%%%"})[0], 400)
        self.assertEqual(self.request("/api/image?id=../secret")[0], 404)
        self.assertEqual(self.request("/api/job", Origin="https://example.com")[0], 403)
        self.assertEqual(self.request("/api/job", Host="example.com")[0], 403)
        self.assertEqual(self.request("/api/shutdown", {}, Origin="https://example.com")[0], 403)

    def test_progress_conflict_stop_and_download(self):
        ready = threading.Event()

        def worker(folder, stop, publish, record):
            publish(target_tokens=2)
            record(dict(kind="train", step=1, loss=0.5, acc=0.5))
            ready.set()
            if stop.wait(3):
                folder.mkdir()
                Image.new("RGB", (1, 1)).save(folder / "image.png")

        job_id = self.jobs.start("train", worker, 200)
        self.assertTrue(ready.wait(3))
        _, state = self.request("/api/job")
        self.assertEqual((state["completed"], state["cursor"]), (1, 1))
        self.assertEqual(self.request(f"/api/job?id={job_id}&after=1")[1]["metrics"], [])
        self.assertEqual(self.request("/api/train", {"target": "text"})[0], 409)
        self.assertEqual(self.request(f"/api/image?id={job_id}")[0], 404)
        self.assertEqual(self.request("/api/stop", {"id": job_id})[0], 200)
        for _ in range(100):
            _, state = self.request("/api/job")
            if state["status"] == "stopped":
                break
            time.sleep(0.01)
        self.assertTrue(state["download"])
        status, png = self.request(f"/api/image?id={job_id}")
        self.assertEqual(status, 200)
        self.assertTrue(png.startswith(b"\x89PNG"))

    def test_shutdown_when_idle(self):
        self.assertEqual(self.request("/api/shutdown", {}), (202, {"waiting_for_job": False}))
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())

    def test_shutdown_waits_for_checkpoint(self):
        stopped = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def worker(folder, stop, publish, record):
            if stop.wait(3):
                stopped.set()
                if release.wait(3):
                    folder.mkdir()
                    Image.new("RGB", (1, 1)).save(folder / "image.png")

        job_id = self.jobs.start("train", worker, 200)
        self.assertEqual(self.request("/api/shutdown", {}), (202, {"waiting_for_job": True}))
        self.assertTrue(stopped.wait(3))
        self.assertEqual(self.request("/api/train", {"target": "text"})[0], 409)
        self.assertTrue(self.thread.is_alive())
        release.set()
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue((self.jobs.root / job_id / "image.png").is_file())
        self.assertEqual(self.jobs.snapshot(job_id, 0)["status"], "stopped")
