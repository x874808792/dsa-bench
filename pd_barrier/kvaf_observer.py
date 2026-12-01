"""Opt-in scenario traces; original SDK success and failure contracts are preserved."""

import atexit
import functools
import json
import os
import queue
import threading
import time
from pathlib import Path
from .kvaf_support import config, snapshot_path
from dsa_bench.trace_modes import trace_scenarios

_local = threading.local()


class Sink:
    def __init__(self, directory, role, rank):
        self.role = role
        self.rank = rank
        self.session_id = (config() or {}).get("run_id")
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.file = (Path(directory) / f"{role}-{rank}-{os.getpid()}.jsonl").open("a")
        self.queue = queue.Queue(65536)
        self.dropped = 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def emit(self, row):
        row = dict(row, role=self.role, session_id=self.session_id)
        row.setdefault("rank", self.rank)
        row.setdefault("clock", f"{os.uname().nodename}:{os.getpid()}")
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def run(self):
        while True:
            row = self.queue.get()
            if row is None:
                self.queue.task_done()
                break
            try:
                row["dropped"] = self.dropped
                self.file.write(json.dumps(row) + "\n")
                self.file.flush()
            except Exception:
                self.dropped += 1
            finally:
                self.queue.task_done()

    def flush(self):
        self.queue.join()

    def close(self):
        if self.file.closed:
            return
        self.emit(dict(event="TRACE_END", dropped=self.dropped))
        self.queue.put(None)
        self.thread.join()
        self.file.close()


def wrap(obj, name, sink, stage):
    original = getattr(obj, name)

    @functools.wraps(original)
    def call(*a, **kw):
        context = getattr(_local, "context", {})
        if not context:
            return original(*a, **kw)
        start = time.monotonic_ns()
        status = "ok"
        try:
            return original(*a, **kw)
        except BaseException:
            status = "error"
            raise
        finally:
            sink.emit(
                dict(
                    event=stage,
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                    clock=f"{os.uname().nodename}:{os.getpid()}",
                    status=status,
                    **context,
                )
            )

    setattr(obj, name, call)


def _ddr_free_slots(slots):
    if hasattr(slots, "extents"):
        return sum(end - start for start, end in slots.extents)
    return len(slots.free) + slots.capacity - slots.next_key


def attach_receiver(receiver, rank):
    c = config()
    if not c:
        return
    mode = c.get("kv_trace", "off")
    selected = trace_scenarios(mode)
    sink = Sink(c["trace_dir"], "D", rank) if selected else None
    from .metadata_trace import setup
    if sink is not None:
        setup("D", rank, sink)
    last_snapshot = None

    def publish():
        nonlocal last_snapshot
        with receiver.runtime.lock:
            slots = receiver.writer.slots[656, 128]
            data = dict(
                run_id=c["run_id"],
                pid=os.getpid(),
                target_layers=len(receiver.pool.indices),
                ddr_free_slots=_ddr_free_slots(slots),
                receive_free_slots=len(receiver.pool.policy._receive_free),
                idle=not receiver.requests
                and not receiver.writer.receiving
                and not receiver.writer.requests,
            )
            if data == last_snapshot:
                return
            p = snapshot_path(rank)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, p)
            last_snapshot = data

    for name in ("seed", "release") if c.get("capacity_enabled", True) else ():
        original = getattr(receiver, name)

        def observed(*a, _fn=original, **kw):
            result = _fn(*a, **kw)
            publish()
            return result

        setattr(receiver, name, observed)
    if c.get("capacity_enabled", True):
        publish()
    if sink is None:
        return
    pending = {}
    completed = set()
    original = receiver._pull

    def pull(job, message, **kwargs):
        scenario = "pd-main-store" if message["path"] == "cpu" else "pd-npu-receive"
        if scenario not in selected:
            return original(job, message, **kwargs)
        ready = message["ready"]
        context = dict(
            scenario=scenario,
            request_id=job.request_id,
            generation=job.generation,
            layer=job.layer,
            first=job.first,
            tokens=job.tokens,
            final=job.final,
            member=job.member,
            path=message["path"],
            batch=message["batch"],
            sequence=ready.sequence,
            mr_id=ready.mr_id,
            rank=rank,
        )
        if scenario == "pd-main-store":
            context.update(
                {
                    name: getattr(ready.source, name)
                    for name in ("source_id", "region_id", "region_epoch")
                }
            )
        key = tuple(context.values())
        if key in completed:
            return original(job, message, **kwargs)
        previous = getattr(_local, "context", {})
        _local.context = context
        start = time.monotonic_ns()
        first = pending.setdefault(key, start)
        status = "error"
        try:
            result = original(job, message, **kwargs)
            status = (
                "ok"
                if result is True
                or kwargs.get("submit_only")
                and not isinstance(result, dict)
                else "error"
            )
            if result is True and key not in completed:
                transfer = kwargs.get("transfer")
                if transfer is None:
                    transfer = next(
                        (
                            t
                            for t in reversed(job.transfers)
                            if getattr(t, "ready", None) is ready
                        ),
                        None,
                    )
                if transfer is not None and hasattr(transfer, "segments"):
                    sink.emit(
                        dict(
                            event="PULL_BYTES",
                            bytes=sum(transfer.segments.lengths),
                            status="ok",
                            **context,
                        )
                    )
                sink.emit(
                    dict(
                        event="CPU_PULL_TOTAL"
                        if scenario == "pd-main-store"
                        else "PULL_TOTAL",
                        start_ns=first,
                        end_ns=time.monotonic_ns(),
                        status="ok",
                        **context,
                    )
                )
                completed.add(key)
                pending.pop(key, None)
            return result
        finally:
            sink.emit(
                dict(
                    event="PULL_CALL",
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                    status=status,
                    **context,
                )
            )
            _local.context = previous

    receiver._pull = pull
    for name in (
        "prepare_put",
        "submit_cpu_pull",
        "wait_cpu_pull",
        "commit_put",
        "wait_compute",
    ):
        wrap(receiver.runtime, name, sink, name.upper())
    if "pd-main-store" in selected:
        wrap(receiver, "_finish_cpu_pull", sink, "CPU_FINISH_PUBLISH")
    if "pd-npu-receive" in selected:
        native = receiver.runtime.batch_get_raw_addr

        def raw(*a, **kw):
            kw["profile"] = True
            start = time.monotonic_ns()
            status, profile = "error", None
            try:
                result = native(*a, **kw)
                profile = result.get("profile")
                status = "ok"
                # Preserve the connector's exact completion-dictionary contract.
                return {k: v for k, v in result.items() if k in ("state", "sequence")}
            finally:
                sink.emit(
                    dict(
                        event="NPU_PULL",
                        scenario="pd-npu-receive",
                        start_ns=start,
                        end_ns=time.monotonic_ns(),
                        status=status,
                        profile=profile,
                        **{
                            k: v
                            for k, v in getattr(_local, "context", {}).items()
                            if k != "scenario"
                        },
                    )
                )

        receiver.runtime.batch_get_raw_addr = raw
    if set(selected).intersection(("pd-main-store", "pd-npu-receive")) and hasattr(
        receiver, "_maybe_publish"
    ):
        seed_request = receiver.seed

        def receive(request_id, external_id, seed):
            start = time.monotonic_ns()
            result = seed_request(request_id, external_id, seed)
            sink.emit(
                dict(
                    event="REQUEST_RECEIVE_BEGIN",
                    request_id=request_id,
                    generation=seed.generation,
                    receive_begin_ns=start,
                )
            )
            return result

        receiver.seed = receive
        publication = receiver._maybe_publish

        def publish_request(request):
            before = request["published"]
            start = time.monotonic_ns()
            result = publication(request)
            end = time.monotonic_ns()
            if request["published"] and not before:
                sink.emit(
                    dict(
                        event="REQUEST_KV_READY",
                        transferred=any(request["paths"].values()),
                        request_id=request["id"],
                        generation=request["seed"].generation,
                        rank=rank,
                        start_ns=start,
                        end_ns=end,
                        status="ok",
                    )
                )
            return result

        receiver._maybe_publish = publish_request
    decode = None
    if "decode-main-read" in selected:
        from .decode_trace import attach_decode

        decode = attach_decode(receiver, sink, rank)
    release = receiver.release

    def drained(*a, **kw):
        if decode is not None:
            decode.drain(wait=True)
        was_active = bool(receiver.requests)
        result = release(*a, **kw)
        if was_active and not receiver.requests:
            for key in pending:
                sink.emit(
                    dict(event="TRACE_INCOMPLETE", scenario=key[0], status="error")
                )
            pending.clear()
            completed.clear()
            sink.emit(dict(event="TRACE_CHECKPOINT", dropped=sink.dropped, rank=rank))
            sink.flush()
        return result

    receiver.release = drained


def attach_sender(sender, rank):
    c = config()
    if not c or not set(trace_scenarios(c.get("kv_trace", "off"))).intersection(
        ("pd-main-store", "pd-npu-receive")
    ):
        return
    from .metadata_trace import sinks
    sink = sinks.get("P") or Sink(c["trace_dir"], "P", rank)
    original = sender.executor.submit

    def submit(fn, *args, **kwargs):
        submitted = time.monotonic_ns()

        def run():
            _local.context = dict(
                layer=args[0], request_ids=[r[0] for r in args[1]], rank=rank
            )
            sink.emit(
                dict(
                    event="P_EXECUTOR_QUEUE",
                    start_ns=submitted,
                    end_ns=time.monotonic_ns(),
                    **_local.context,
                )
            )
            try:
                return fn(*args, **kwargs)
            finally:
                _local.context = {}

        return original(run)

    sender.executor.submit = submit
    from vllm_ascend.distributed.kv_transfer.kvaf.pd.sender import _ProductionEvent

    wrap(_ProductionEvent, "synchronize", sink, "P_PRODUCTION_WAIT")
    wrap(sender, "_call", sink, "P_CONTROL_RPC")
