"""Installed CLI against real loopback HTTP; no models, NPU, or remote services."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import yaml
from dsa_bench.config import template
from test_unified import sse


class Handler(BaseHTTPRequestHandler):
    seen = set()

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = {"data": [{"id": "glm"}]} if self.path == "/v1/models" else {"ok": True}
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        salt = body["cache_salt"]
        cached = len(body["prompt"]) if salt in self.seen else 0
        self.seen.add(salt)
        raw = sse(body, cached).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class CliLiveTests(unittest.TestCase):
    def test_installed_cli_native_apc_json_and_offline_report(self):
        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            tempfile.TemporaryDirectory() as tmp,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(tmp)
                raw = template("native-apc")
                raw["topology"]["mixed"].update(
                    url=f"http://127.0.0.1:{server.server_port}", dp=2
                )
                raw["metrics"] = {"mtp_urls": []}
                raw["test"] = {"input": [128], "output": [8], "batch": [1]}
                data = root / "input.jsonl"
                data.write_text(
                    "\n".join(
                        json.dumps({"prompt_token_ids": [i] * 128}) for i in [1, 2]
                    )
                )
                raw["data"] = {"source": "jsonl", "path": "input.jsonl"}
                cfg = root / "bench.yaml"
                cfg.write_text(yaml.safe_dump(raw))
                before = cfg.read_bytes()
                run = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "dsa_bench",
                        "run",
                        "--config",
                        str(cfg),
                        "--json",
                    ],
                    cwd=tmp,
                    text=True,
                    capture_output=True,
                    timeout=20,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result["cases"][0]["status"], "PASSED")
                self.assertEqual(cfg.read_bytes(), before)
                summary = Path(result["cases"][0]["report"])
                r = json.loads(summary.read_text())
                self.assertTrue(r["apc"]["verified"])
                self.assertEqual(r["client"]["successful"], 2)
                report = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "dsa_bench",
                        "report",
                        str(summary),
                        "--verbose",
                    ],
                    cwd=tmp,
                    text=True,
                    capture_output=True,
                    timeout=10,
                )
                self.assertEqual(report.returncode, 0, report.stderr)
                self.assertIn("Rank 指标", report.stdout)
            finally:
                server.shutdown()
                thread.join()
