"""Opt-in service integration. Existing pd_barrier module paths remain supported."""

import functools
import hashlib
import json
import os
import secrets
from pathlib import Path
from .config import load, endpoints
from .trace_modes import trace_scenarios


def deployment_path(c):
    return Path(c["_config_path"]).parent / ".bench/deployment.json"


def prepare(c):
    """Explicit setup only; run/doctor never rotate credentials or edit config."""
    root = deployment_path(c).parent
    root.mkdir(parents=True, exist_ok=True)
    token = Path(c["barrier"]["token_file"])
    if c["scenario"].endswith("barrier") and not token.exists():
        token.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(token, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32) + "\n")
    path = deployment_path(c)
    existing = json.loads(path.read_text()) if path.exists() else {}
    session = existing.get("session_id") or secrets.token_hex(16)
    data = {
        "session_id": session,
        "scenario": c["scenario"],
        "trace_mode": c["trace"]["mode"],
        "routes": {k: endpoints(v) for k, v in c["topology"].items()},
        "config_digest": digest(c),
    }
    enabled = "pd-main-store" in trace_scenarios(c["trace"]["mode"])
    (root / "k-trace.env").write_text(
        "# Source on each K node BEFORE starting the KVAF CPU service.\n"
        f"export KVAF_CPU_PULL_PROFILE={int(enabled)}\n"
        "export KVAF_CPU_PULL_PROFILE_EACH=1\n"
        "export KVAF_CPU_PULL_PROFILE_WARMUP=0\n"
    )
    path.write_text(json.dumps(data, indent=2) + "\n")
    path.chmod(0o600)
    return path


def digest(c):
    # Only service-side settings: client load/length sweeps must not invalidate hooks.
    service = {k: c[k] for k in ("scenario", "topology", "proxy", "barrier", "trace")}
    service["trace"] = {k: v for k, v in service["trace"].items() if k != "paths"}
    return hashlib.sha256(json.dumps(service, sort_keys=True).encode()).hexdigest()


@functools.lru_cache(maxsize=8)
def service_config(path):
    c = load(path)
    p = deployment_path(c)
    if not p.exists():
        raise ValueError("run dsa-bench prepare before starting vLLM")
    meta = json.loads(p.read_text())
    if meta["config_digest"] != digest(c):
        raise ValueError(
            "deployment configuration changed; run prepare and restart affected services"
        )
    result = {
        "capacity_enabled": c["scenario"].endswith("barrier"),
        "run_id": meta["session_id"],
        "capacity_dir": str(p.parent / "capacity"),
        "kv_trace": c["trace"]["mode"],
        "trace_dir": str(Path(c["trace"]["directory"]) / meta["session_id"]),
    }
    if c["scenario"].endswith("barrier"):
        token = Path(c["barrier"]["token_file"]).read_text().strip()
        if len(token) < 24:
            raise ValueError("barrier token too short")
        result["barrier"] = {
            "url": c["barrier"]["url"],
            "token": token,
            "rank_base": 0,
            "poll_seconds": 0.01,
            "lease_seconds": 5,
        }
    return c, result


def configure(vllm_config):
    path = os.getenv("DSA_BENCH_CONFIG")
    if not path:
        return
    c, runtime = service_config(path)
    if c["scenario"] == "mooncake-lb":
        from .mooncake.runtime import configure as configure_trace

        configure_trace(runtime)
    if "decode-main-read" in trace_scenarios(runtime["kv_trace"]):
        if not getattr(vllm_config.model_config, "enforce_eager", False):
            raise ValueError(
                "decode-main-read trace requires --enforce-eager; graph replay is not supported"
            )
    if not c["scenario"].endswith("barrier"):
        return
    kv = vllm_config.kv_transfer_config
    if kv is None:
        raise ValueError("barrier requires a PD connector")
    expected = (
        "PDKVoffloadConnector"
        if c["scenario"].startswith("kvaf")
        else "MooncakeConnectorV1"
    )
    if kv.kv_connector != expected:
        raise ValueError(f"configured scenario requires {expected}")
    if kv.kv_role != "kv_consumer":
        return
    if expected == "MooncakeConnectorV1":
        kv.kv_connector_extra_config = dict(
            kv.kv_connector_extra_config or {}, benchmark_barrier=runtime["barrier"]
        )
    from pd_barrier.integration import configure as select

    select(vllm_config)
