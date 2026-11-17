"""Off by default host spans; SDK mode reuses native raw READ profiling."""

import atexit
import functools
import json
import os
import queue
import threading
import time
from pathlib import Path
from .kvaf_support import config, snapshot_path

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


def attach_receiver(receiver, rank):
    c = config()
    if not c:
        return
    mode = c.get("kv_trace", "off")
    if mode not in ("off", "host", "sdk"):
        raise ValueError("kv_trace must be off/host/sdk")
    sink = Sink(c["trace_dir"], "D", rank) if mode != "off" else None
    last_snapshot = None

    def publish():
        nonlocal last_snapshot
        with receiver.runtime.lock:
            slots = receiver.writer.slots[656, 128]
            data = dict(
                run_id=c["run_id"],
                pid=os.getpid(),
                target_layers=len(receiver.pool.indices),
                ddr_free_slots=len(slots.free) + slots.capacity - slots.next_key,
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
    original = receiver._pull

    def pull(job, message):
        _local.context = dict(
            request_id=job.request_id,
            generation=job.generation,
            layer=job.layer,
            first=job.first,
            tokens=job.tokens,
            final=job.final,
            member=job.member,
            path=message["path"],
            batch=message["batch"],
            sequence=message["ready"].sequence,
            mr_id=message["ready"].mr_id,
            rank=rank,
        )
        start = time.monotonic_ns()
        status = "ok"
        try:
            result = original(job, message)
            if (
                result is True
                and job.transfers
                and hasattr(job.transfers[-1], "segments")
            ):
                sink.emit(
                    dict(
                        event="PULL_BYTES",
                        bytes=sum(job.transfers[-1].segments.lengths),
                        **_local.context,
                    )
                )
            return result
        except BaseException:
            status = "error"
            raise
        finally:
            sink.emit(
                dict(
                    event="PULL_TOTAL",
                    status=status,
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                    **_local.context,
                )
            )
            _local.context = {}

    receiver._pull = pull
    for name in (
        "prepare_put",
        "submit_cpu_pull",
        "wait_cpu_pull",
        "commit_put",
        "wait_compute",
    ):
        wrap(receiver.runtime, name, sink, name.upper())
    wrap(receiver, "_plan", sink, "PLAN_HOST")
    publication = receiver._maybe_publish

    def publish_request(request):
        before = request["published"]
        start = time.monotonic_ns()
        result = publication(request)
        if request["published"] and not before:
            sink.emit(
                dict(
                    event="REQUEST_KV_READY",
                    request_id=request["id"],
                    generation=request["seed"].generation,
                    rank=rank,
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                )
            )
        return result

    receiver._maybe_publish = publish_request
    wrap(receiver, "_cpu_pull", sink, "CPU_PULL_TOTAL")
    from vllm_ascend.distributed.kv_transfer.kvaf.pd.transfer import CpuPullTransfer

    wrap(CpuPullTransfer, "publish", sink, "DDR_DIRECTORY_PUBLISH")
    native = receiver.runtime.batch_get_raw_addr

    def raw(*a, **kw):
        if mode == "sdk":
            kw["profile"] = True
        start = time.monotonic_ns()
        result = native(*a, **kw)
        sink.emit(
            dict(
                event="NPU_PULL",
                start_ns=start,
                end_ns=time.monotonic_ns(),
                profile=result.get("profile"),
                **getattr(_local, "context", {}),
            )
        )
        # Existing connector compares the entire completion dict. Keep its
        # exact success contract, retaining profile in the trace separately.
        return {k: v for k, v in result.items() if k == "state" or k == "sequence"}

    receiver.runtime.batch_get_raw_addr = raw
    release = receiver.release

    def drained(*a, **kw):
        was_active = bool(receiver.requests)
        result = release(*a, **kw)
        if was_active and not receiver.requests:
            sink.emit(dict(event="TRACE_CHECKPOINT", dropped=sink.dropped, rank=rank))
            sink.flush()
        return result

    receiver.release = drained


def attach_sender(sender, rank):
    c = config()
    if not c or c.get("kv_trace", "off") == "off":
        return
    sink = Sink(c["trace_dir"], "P", rank)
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
