"""Worker-local KVAF metadata probes. Timestamps never cross clock domains."""
import time
from contextvars import ContextVar

from .kvaf_support import config
from dsa_bench.trace_modes import trace_scenarios

sinks = {}
wire = ContextVar("kvaf_wire_sizes", default=None)


def setup(role, rank, sink=None):
    if role in sinks:
        return sinks[role]
    c = config()
    if c and set(trace_scenarios(c.get("kv_trace", "off"))) & {"pd-main-store", "pd-npu-receive"}:
        from .kvaf_observer import Sink
        sinks[role] = sink or Sink(c["trace_dir"], role, rank)
        return sinks[role]


def start(role="D"):
    return time.monotonic_ns() if role in sinks else None


def finish(stage, begin, request, **fields):
    if begin is not None:
        sinks["D"].emit(dict(event=stage, start_ns=begin, end_ns=time.monotonic_ns(),
                             request_id=request, **fields))


def observe_rpc(fn, role, message, invoke):
    sink = sinks.get(role)
    if sink is None:
        return invoke()
    sizes = {}
    token = wire.set(sizes)
    begin = time.monotonic_ns()
    result = None
    status = "error"
    try:
        result = invoke()
        status = "ok"
        return result
    finally:
        end = time.monotonic_ns()
        wire.reset(token)
        message = message if isinstance(message, dict) else {}
        op = message.get("op")
        if op == "pull" and "paired_cpu" in message:
            op = "pull_pair"
        job = message.get("job")
        if message.get("op") == "plan" and isinstance(result, dict):
            job = result.get("job")
        sink.emit(dict(event=fn, op=op, job=job,
                       request_id=message.get("request"), layer=message.get("layer"),
                       generation=message.get("generation"), status=status,
                       start_ns=begin, end_ns=end, **sizes))


def size(field, value):
    sizes = wire.get()
    if sizes is not None:
        sizes[field] = value
