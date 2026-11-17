"""Single-process authenticated coordinator. Run separately from Proxy workers."""

import argparse
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .protocol import BarrierError, Coordinator


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, coordinator, token):
        super().__init__(address, Handler)
        self.coordinator, self.token = coordinator, token
        self.lock = threading.RLock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.dispatch({})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4 * 1024 * 1024:
                raise ValueError("invalid body size")
            data = json.loads(self.rfile.read(n))
            self.dispatch(data)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})

    def dispatch(self, data):
        if not hmac.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + self.server.token
        ):
            self.reply(401, {"error": "unauthorized"})
            return
        try:
            with self.server.lock:
                c = self.server.coordinator
                c.tick()
                if self.path == "/state" and self.command == "GET":
                    result = c.snapshot()
                elif self.path == "/events" and self.command == "GET":
                    result = {"events": list(c.events)}
                elif self.path == "/hello" and self.command == "POST":
                    result = c.hello(data["rank"], data["instance"], data["capacity"])
                elif self.path == "/heartbeat" and self.command == "POST":
                    result = c.heartbeat(
                        data["rank"], data["instance"], data.get("events", [])
                    )
                elif self.path == "/epochs" and self.command == "POST":
                    result = c.create(data)
                elif self.path == "/release" and self.command == "POST":
                    result = c.release(data["epoch_id"])
                elif self.path == "/abort" and self.command == "POST":
                    if (
                        not c.epoch
                        or data["epoch_id"] != c.epoch["manifest"]["epoch_id"]
                    ):
                        raise BarrierError("stale abort")
                    c.abort(data.get("reason", "CLIENT_ABORT"))
                    result = c.snapshot()
                else:
                    self.reply(404, {"error": "unknown operation"})
                    return
            self.reply(200, result)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(409, {"error": str(exc)})

    def reply(self, status, obj):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1998)
    p.add_argument("--dp-size", type=int, required=True)
    p.add_argument("--token-file", type=Path, required=True)
    p.add_argument("--events", type=Path, default=Path("barrier_events.jsonl"))
    a = p.parse_args()
    token = a.token_file.read_text().strip()
    if len(token) < 24:
        p.error("token must be at least 24 characters")
    a.events.parent.mkdir(parents=True, exist_ok=True)
    with a.events.open("a", buffering=1) as f:
        c = Coordinator(a.dp_size, emit=lambda e: f.write(json.dumps(e) + "\n"))
        with Server((a.host, a.port), c, token) as s:
            print(f"Barrier coordinator: {a.host}:{a.port}, DP={a.dp_size}", flush=True)
            s.serve_forever(poll_interval=0.1)


if __name__ == "__main__":
    main()
