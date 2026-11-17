"""Control-plane state machine; no vLLM/NPU imports."""

from __future__ import annotations

import copy
import math
import re
import time
from dataclasses import dataclass

PROTOCOL = 1
TERMINAL = {"COMPLETE", "ABORTED"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,100}$")


class BarrierError(ValueError):
    pass


def positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise BarrierError(f"{name} must be a positive integer")
    return value


def make_manifest(epoch_id, dp, batch, input_tokens, output_tokens, timeout=600):
    if not isinstance(epoch_id, str) or not ID_RE.fullmatch(epoch_id):
        raise BarrierError("invalid epoch_id")
    for key, value in (
        ("dp", dp),
        ("batch", batch),
        ("input", input_tokens),
        ("output", output_tokens),
    ):
        positive_int(value, key)
    if (
        not isinstance(timeout, (float, int))
        or not math.isfinite(timeout)
        or not 1 <= timeout <= 86400
    ):
        raise BarrierError("timeout must be finite and in [1, 86400]")
    return {
        "schema_version": PROTOCOL,
        "epoch_id": epoch_id,
        "dp": dp,
        "batch": batch,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "timeout": float(timeout),
        "policy": "full-kv-ready",
        "requests": {
            f"{epoch_id}-D{rank}-R{i}": rank for rank in range(dp) for i in range(batch)
        },
    }


def capacity_required(manifest, capacity):
    """Conservative full-attention upper bound, no APC sharing credited.

    Managers share one block pool. One block per group/request is added as a
    rounding/COW margin, plus engine watermark. Reservation is exclusive
    admission credit; ownership of real remote-load blocks pins residency.
    """
    if "kvaf_rank" in capacity:
        from .kvaf_support import check_capacity

        check_capacity(manifest, capacity)
    bs = manifest["batch"]
    total = manifest["input_tokens"] + manifest["output_tokens"]
    if bs > capacity["max_num_seqs"]:
        raise BarrierError("CAPACITY_INSUFFICIENT: batch exceeds max_num_seqs")
    if total > capacity["max_model_len"]:
        raise BarrierError(
            "CAPACITY_INSUFFICIENT: input + output exceeds max_model_len"
        )
    if bs * (1 + capacity["lookahead_tokens"]) > capacity["token_budget"]:
        raise BarrierError(
            "CAPACITY_INSUFFICIENT: first decode batch exceeds token budget"
        )
    sizes = capacity["group_block_sizes"]
    if not sizes or any(type(x) is not int or x <= 0 for x in sizes):
        raise BarrierError("unsupported KV layout")
    reserved_tokens = (
        total + capacity["lookahead_tokens"] + capacity["max_in_flight_tokens"]
    )
    needed = bs * sum((reserved_tokens + size - 1) // size + 1 for size in sizes)
    needed += capacity["watermark_blocks"]
    if needed > capacity["free_blocks"]:
        raise BarrierError(
            f"CAPACITY_INSUFFICIENT: need={needed} free={capacity['free_blocks']}"
        )
    return needed


@dataclass
class Node:
    instance: str
    capacity: dict
    heartbeat: float
    drained_epoch: str | None = None


class Coordinator:
    """Called under the HTTP server lock; clock is injectable for tests."""

    def __init__(
        self, dp, *, clock=time.monotonic, lease=10.0, emit=lambda event: None
    ):
        self.dp = positive_int(dp, "dp")
        self.clock, self.lease, self.emit = clock, lease, emit
        self.nodes = {}
        self.epoch = None
        self.retired = set()
        self.events = []
        self.metric_seen = set()

    def record(self, event, **fields):
        row = {
            "schema_version": PROTOCOL,
            "event": event,
            "timestamp_monotonic_ns": int(self.clock() * 1e9),
            "timestamp_unix_ns": time.time_ns(),
            "clock_domain": "coordinator",
            "epoch_id": self.epoch["manifest"]["epoch_id"] if self.epoch else None,
            "trace_id": self.epoch["manifest"]["epoch_id"] if self.epoch else None,
            "connector": (
                "PDKVoffloadConnector"
                if any("kvaf_rank" in n.capacity for n in self.nodes.values())
                else "MooncakeConnectorV1"
            ),
            "transfer_mode": (
                "layerwise-dual-pull"
                if any("kvaf_rank" in n.capacity for n in self.nodes.values())
                else "bulk"
            ),
            "layer_id": None,
            "chunk_id": None,
            "task_id": None,
            **fields,
        }
        self.emit(row)
        self.events.append(row)

    def abort(self, reason):
        if self.epoch and self.epoch["status"] not in TERMINAL:
            self.epoch["status"] = "ABORTED"
            self.epoch["reason"] = str(reason)
            self.record("BARRIER_ABORTED", reason=str(reason))

    def tick(self):
        e = self.epoch
        if not e or e["status"] in TERMINAL:
            return
        if self.clock() >= e["deadline"]:
            self.abort("EPOCH_TIMEOUT")
        elif any(
            r not in self.nodes or self.clock() - self.nodes[r].heartbeat > self.lease
            for r in range(self.dp)
        ):
            self.abort("RANK_HEARTBEAT_EXPIRED")

    def hello(self, rank, instance, capacity):
        if type(rank) is not int or not 0 <= rank < self.dp:
            raise BarrierError("invalid decode rank")
        old = self.nodes.get(rank)
        if old and old.instance != instance:
            self.abort(f"DUPLICATE_OR_RESTARTED_RANK:{rank}")
            raise BarrierError(
                "rank already owned; restart coordinator after engine restart"
            )
        self.nodes[rank] = Node(
            instance,
            copy.deepcopy(capacity),
            self.clock(),
            old.drained_epoch if old else None,
        )
        return self.snapshot()

    def create(self, manifest):
        self.tick()
        canonical = make_manifest(
            manifest["epoch_id"],
            manifest["dp"],
            manifest["batch"],
            manifest["input_tokens"],
            manifest["output_tokens"],
            manifest["timeout"],
        )
        if manifest != canonical or manifest["dp"] != self.dp:
            raise BarrierError("manifest mismatch")
        eid = manifest["epoch_id"]
        if eid in self.retired:
            raise BarrierError("epoch id cannot be reused")
        if self.epoch:
            if self.epoch["status"] not in TERMINAL:
                raise BarrierError("another epoch is active")
            previous = self.epoch["manifest"]["epoch_id"]
            if any(n.drained_epoch != previous for n in self.nodes.values()):
                raise BarrierError("previous epoch has not drained on every D rank")
        if len(self.nodes) != self.dp or any(
            self.clock() - n.heartbeat > self.lease for n in self.nodes.values()
        ):
            raise BarrierError("not all D schedulers registered/live")
        budgets = {
            str(r): capacity_required(manifest, self.nodes[r].capacity)
            for r in range(self.dp)
        }
        self.retired.add(eid)
        self.events = []
        self.metric_seen = set()
        self.epoch = {
            "manifest": copy.deepcopy(manifest),
            "status": "RESERVING",
            "reason": None,
            "deadline": self.clock() + manifest["timeout"],
            "budgets": budgets,
            "reserved": [],
            "armed": [],
            "ready": [],
            "first_scheduled": [],
            "finished": [],
        }
        self.record("EPOCH_CREATED", expected_requests=len(manifest["requests"]))
        return self.snapshot()

    def heartbeat(self, rank, instance, events):
        self.tick()  # do not resurrect an expired lease
        node = self.nodes.get(rank)
        if node is None or node.instance != instance:
            raise BarrierError("unknown rank instance")
        node.heartbeat = self.clock()
        for row in events:
            self.on_event(rank, row)
        self.tick()
        return self.snapshot()

    def on_event(self, rank, row):
        e = self.epoch
        if not e or row.get("epoch_id") != e["manifest"]["epoch_id"]:
            raise BarrierError("stale epoch event")
        kind = row["event"]
        if kind == "DRAINED":
            if e["status"] not in TERMINAL:
                self.abort("DRAINED_BEFORE_TERMINAL")
            self.nodes[rank].drained_epoch = row["epoch_id"]
            self.record("DRAINED", decode_rank=rank)
            return
        if kind == "DECODE_STEP":
            # Final output telemetry can follow FINISHED in the same heartbeat.
            if e["status"] not in {"RELEASED", "COMPLETE"}:
                raise BarrierError("decode telemetry outside released epoch")
            if any(e["manifest"]["requests"].get(rid) != rank for rid in row["counts"]):
                raise BarrierError("telemetry request belongs to another rank")
            key = (rank, row["step_seq"])
            if key not in self.metric_seen:
                self.metric_seen.add(key)
                self.record(
                    "D_DECODE_STEP",
                    decode_rank=rank,
                    source_timestamp_monotonic_ns=row["timestamp_monotonic_ns"],
                    source_clock_domain=row["clock_domain"],
                    host_clock_domain=row.get("host_clock_domain"),
                    step_seq=row["step_seq"],
                    batch_size=row["batch_size"],
                    counts=row["counts"],
                    deltas=row["deltas"],
                    **({"mtp_stats": row["mtp_stats"]} if "mtp_stats" in row else {}),
                )
            return
        if e["status"] in TERMINAL:
            return  # retransmission after failure is harmless, never reopens epoch
        if kind == "ABORT":
            self.abort(f"D{rank}: {row.get('reason', 'unknown failure')}")
            return
        if kind == "RESERVED":
            if rank not in e["reserved"]:
                e["reserved"].append(rank)
                self.record(
                    "RANK_RESERVED", decode_rank=rank, blocks=e["budgets"][str(rank)]
                )
            if len(e["reserved"]) == self.dp and e["status"] == "RESERVING":
                e["status"] = "PREPARING"
                self.record("BARRIER_ARMED")
            return
        if kind == "ARMED":
            if rank in e["armed"]:
                return
            if e["status"] != "PREPARING":
                raise BarrierError("armed acknowledgement outside preparation")
            if rank not in e["armed"]:
                e["armed"].append(rank)
                self.record("RANK_ARMED", decode_rank=rank)
            return
        rid = row.get("request_id")
        if e["manifest"]["requests"].get(rid) != rank:
            self.abort("WRONG_RANK_OR_UNKNOWN_REQUEST")
            raise BarrierError("request does not belong to this rank")
        fields = {
            "request_id": rid,
            "decode_rank": rank,
            "prefill_rank": rank,
            "source_timestamp_monotonic_ns": row.get("timestamp_monotonic_ns"),
            "source_clock_domain": row.get("clock_domain"),
        }
        if kind == "KV_READY":
            if e["status"] not in {"PREPARING", "READY", "RELEASED"}:
                raise BarrierError("KV ready before reservation")
            if rid not in e["ready"]:
                e["ready"].append(rid)
                self.record("D_KV_READY", **fields)
            if (
                len(e["ready"]) == len(e["manifest"]["requests"])
                and e["status"] == "PREPARING"
            ):
                e["status"] = "READY"
                self.record("BARRIER_ALL_READY")
        elif kind == "FIRST_SCHEDULED":
            if e["status"] != "RELEASED" or rid not in e["ready"]:
                self.abort("DECODE_BEFORE_GLOBAL_RELEASE")
                raise BarrierError("decode before global release")
            if rid not in e["first_scheduled"]:
                e["first_scheduled"].append(rid)
                self.record(
                    "D_FIRST_SCHEDULED", batch_size=row.get("batch_size"), **fields
                )
        elif kind == "FINISHED":
            if e["status"] != "RELEASED" or rid not in e["first_scheduled"]:
                self.abort("REQUEST_FINISHED_BEFORE_FIRST_SCHEDULE")
                return
            if rid not in e["finished"]:
                e["finished"].append(rid)
                self.record("D_REQUEST_FINISHED", **fields)
            if len(e["finished"]) == len(e["manifest"]["requests"]):
                e["status"] = "COMPLETE"
                self.record("EPOCH_COMPLETE")
        else:
            raise BarrierError(f"unknown event {kind}")

    def release(self, eid):
        self.tick()
        if not self.epoch or eid != self.epoch["manifest"]["epoch_id"]:
            raise BarrierError("stale release")
        if self.epoch["status"] == "RELEASED":
            return self.snapshot()
        if self.epoch["status"] != "READY":
            raise BarrierError("release requires all requests ready")
        self.epoch["status"] = "RELEASED"
        self.record("BARRIER_RELEASED")
        return self.snapshot()

    def snapshot(self):
        return {
            "schema_version": PROTOCOL,
            "dp": self.dp,
            "nodes": {
                str(k): {
                    "capacity": v.capacity,
                    "instance": v.instance,
                    "drained_epoch": v.drained_epoch,
                }
                for k, v in self.nodes.items()
            },
            "epoch": copy.deepcopy(self.epoch),
        }
