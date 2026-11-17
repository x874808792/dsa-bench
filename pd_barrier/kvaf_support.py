"""Opt-in KVAF capability exchange. No NPU dependencies."""

import json
import os
from pathlib import Path
from .protocol import BarrierError


def config():
    unified = os.environ.get("DSA_BENCH_CONFIG")
    if unified:
        from dsa_bench.runtime import service_config

        c, runtime = service_config(unified)
        return runtime if c["scenario"].startswith("kvaf") else None
    path = os.environ.get("A5_BENCH_KVAF_CONFIG")
    return json.loads(Path(path).read_text()) if path else None


def snapshot_path(rank):
    c = config()
    return Path(c["capacity_dir"]) / f"rank-{rank}.json"


def snapshot(rank):
    p = snapshot_path(rank)
    value = json.loads(p.read_text())
    if value["run_id"] != config()["run_id"]:
        raise BarrierError("KVAF capacity snapshot belongs to another service run")
    try:
        os.kill(value["pid"], 0)
    except OSError as exc:
        raise BarrierError("KVAF worker is not alive") from exc
    return value


def check_capacity(manifest, cap):
    tokens = (
        manifest["input_tokens"]
        + manifest["output_tokens"]
        + cap["lookahead_tokens"]
        + cap["max_in_flight_tokens"]
    )
    required = manifest["batch"] * cap["target_layers"] * ((tokens + 127) // 128 + 1)
    if (
        required > cap["ddr_free_slots"]
        or manifest["batch"] > cap["receive_free_slots"]
    ):
        raise BarrierError(
            f"CAPACITY_INSUFFICIENT: DDR slots need={required} free={cap['ddr_free_slots']}; receive slots={cap['receive_free_slots']}"
        )
    return required


def refresh(cap):
    value = snapshot(cap["kvaf_rank"])
    if not value["idle"]:
        raise BarrierError("KVAF_WORKER_NOT_DRAINED")
    cap.update(
        {k: value[k] for k in ("ddr_free_slots", "receive_free_slots", "target_layers")}
    )
    return cap
