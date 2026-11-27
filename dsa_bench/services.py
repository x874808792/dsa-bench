"""Only local proxy/coordinator processes, never vLLM or KVAF servers."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from .config import endpoints
from .runtime import deployment_path, digest


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] not in ("Z", "X") else None
    except (OSError, IndexError):
        return None


def serve(c, role):
    if role == "proxy":
        import uvicorn
        from .proxy import create_app

        cfg = c["proxy"]
        u = urlparse(cfg["url"])
        routes = {r: endpoints(c["topology"][r]) for r in ("prefill", "decode")}
        trace_route = None
        if "mooncake-receive" in c["trace"]["mode"]:
            from .mooncake import runtime
            from .runtime import service_config

            runtime.configure(service_config(c["_config_path"])[1])
            trace_route = runtime.emit
        uvicorn.run(
            create_app(
                routes,
                cfg["url"],
                c["test"]["timeout"],
                trace_route=trace_route,
                connector=c["scenario"].split("-")[0],
                mode="barrier" if c["scenario"].endswith("barrier") else "lb",
            ),
            host=cfg.get("bind", "0.0.0.0"),
            port=u.port or (443 if u.scheme == "https" else 80),
        )
    else:
        from pd_barrier.server import Server
        from pd_barrier.protocol import Coordinator

        cfg = c["barrier"]
        u = urlparse(cfg["url"])
        path = deployment_path(c).parent / "coordinator.jsonl"
        token = Path(cfg["token_file"]).read_text().strip()
        if len(token) < 24:
            raise ValueError("invalid coordinator token")
        with path.open("a", buffering=1) as f:
            co = Coordinator(
                c["topology"]["decode"]["dp"],
                emit=lambda e: f.write(json.dumps(e) + "\n"),
            )
            with Server(
                (cfg.get("bind", "0.0.0.0"), u.port or 1998), co, token
            ) as server:
                print(f"Coordinator listening: {cfg['url']}", flush=True)
                server.serve_forever(0.1)


def manage(c, action):
    root = deployment_path(c).parent
    path = root / "services.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    live = {
        r: v
        for r, v in state.items()
        if identity(v["pid"]) == v["identity"] and v["identity"] is not None
    }
    if action == "status":
        return live
    if action == "stop":
        for v in live.values():
            os.kill(v["pid"], signal.SIGTERM)
        for _ in range(50):
            if not any(identity(v["pid"]) == v["identity"] for v in live.values()):
                break
            time.sleep(0.1)
        remaining = {
            r: v for r, v in live.items() if identity(v["pid"]) == v["identity"]
        }
        if path.exists():
            path.write_text(json.dumps(remaining, indent=2))
        return {
            "stopped": [r for r in live if r not in remaining],
            "still_running": remaining,
        }
    if c["scenario"] == "native-apc":
        return {
            "message": "Native APC connects directly; no benchmark services required."
        }
    if not deployment_path(c).exists():
        raise ValueError("run dsa-bench prepare first")
    meta = json.loads(deployment_path(c).read_text())
    if meta["config_digest"] != digest(c):
        raise ValueError("configuration changed: prepare first")
    roles = ["coordinator", "proxy"] if c["scenario"].endswith("barrier") else ["proxy"]
    if any(v.get("digest") != digest(c) for v in live.values()):
        raise ValueError("stop old services before switching deployment configuration")
    created = []
    try:
        for role in roles:
            if role in live:
                continue
            cfg = c["proxy" if role == "proxy" else "barrier"]
            if urlparse(cfg["url"]).scheme != "http":
                raise ValueError(
                    "built-in services use HTTP; HTTPS requires your reverse proxy"
                )
            with (root / f"{role}.log").open("a") as log:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "dsa_bench",
                        "services",
                        role,
                        "--config",
                        c["_config_path"],
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            created.append(p)
            time.sleep(0.5)
            if p.poll() is not None:
                raise ValueError(f"{role} exited; inspect {root / (role + '.log')}")
            live[role] = {
                "pid": p.pid,
                "identity": identity(p.pid),
                "digest": digest(c),
                "log": str(root / (role + ".log")),
            }
        path.write_text(json.dumps(live, indent=2) + "\n")
        return live
    except BaseException:
        for p in created:
            if p.poll() is None:
                p.terminate()
        for p in created:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        raise
