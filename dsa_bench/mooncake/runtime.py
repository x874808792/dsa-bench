"""Opt-in host-side Mooncake trace. Standard library only; never logs prompts/KV."""

import atexit
import contextlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import uuid

_local = threading.local()
_lock = threading.Lock()
_pid = None
_fd = None
_stream = None
_seq = 0
_warned = False
_KEYS = (
    "request_id",
    "remote_request_id",
    "remote_engine_id",
    "remote_host",
    "remote_handshake_port",
    "shard_idx",
    "task_id",
    "notify_id",
)


def configure(runtime):
    if "mooncake-receive" in runtime["kv_trace"]:
        # Propagate to worker processes started via spawn.
        os.environ["DSA_MOONCAKE_TRACE_DIR"] = runtime["trace_dir"]
        os.environ["DSA_MOONCAKE_TRACE_SESSION"] = runtime["run_id"]
    else:
        os.environ.pop("DSA_MOONCAKE_TRACE_DIR", None)
        os.environ.pop("DSA_MOONCAKE_TRACE_SESSION", None)


def enabled():
    return bool(os.environ.get("DSA_MOONCAKE_TRACE_DIR"))


def _warn(exc):
    global _warned
    if not _warned:
        _warned = True
        print("MOONCAKE_TRACE_WRITE_FAILED: " + str(exc), file=sys.stderr)


def _write(record):
    global _seq
    _seq += 1
    record.update(
        schema=1,
        stream_id=_stream,
        seq=_seq,
        pid=os.getpid(),
        host=socket.gethostname(),
        run_id=os.environ.get("DSA_MOONCAKE_TRACE_SESSION", "unspecified"),
    )
    data = (json.dumps(record, ensure_ascii=False) + "\n").encode()
    while data:
        n = os.write(_fd, data)
        if n <= 0:
            raise OSError("short trace write")
        data = data[n:]


def emit(event, meta=None, **fields):
    """Best effort: tracing must not change the inference exception/return value."""
    global _pid, _fd, _stream, _seq
    if not enabled():
        return
    record = {k: meta[k] for k in _KEYS if meta is not None and k in meta}
    record.update(fields)
    record.update(event=event, ns=time.perf_counter_ns())
    try:
        with _lock:
            if _pid != os.getpid() or _fd is None:
                if _fd is not None:
                    os.close(_fd)
                root = Path(os.environ["DSA_MOONCAKE_TRACE_DIR"])
                root.mkdir(parents=True, exist_ok=True)
                _pid, _stream, _seq = os.getpid(), uuid.uuid4().hex, 0
                _fd = os.open(
                    root / ("mooncake-" + _stream + ".jsonl"),
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                _write(dict(event="stream_start", ns=time.perf_counter_ns()))
            _write(record)
    except Exception as exc:
        _warn(exc)


def _after_fork():
    global _lock, _local
    _lock = threading.Lock()
    _local = threading.local()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def close():
    global _fd
    if _pid == os.getpid() and _fd is not None:
        emit("stream_end")
        with _lock:
            os.close(_fd)
            _fd = None


atexit.register(close)


def enqueue(meta):
    if enabled():
        meta["task_id"] = uuid.uuid4().hex
        emit("enqueue", meta)


def task_begin(meta):
    if enabled():
        _local.meta = {k: meta[k] for k in _KEYS if k in meta}
        emit("task_begin", meta)


@contextlib.contextmanager
def span(name, meta):
    emit(name + "_begin", meta)
    try:
        yield
    except BaseException:
        emit(name + "_end", meta, ok=False)
        raise
    else:
        emit(name + "_end", meta, ok=True)


def read(engine, session_id, src, dst, lengths, meta):
    if not enabled():
        return engine.batch_transfer_sync_read(session_id, src, dst, lengths)
    emit("read_begin", meta, bytes=sum(lengths), segments=len(lengths))
    try:
        ret = engine.batch_transfer_sync_read(session_id, src, dst, lengths)
    except BaseException:
        emit("read_end", meta, ok=False)
        raise
    emit("read_end", meta, ok=ret >= 0, ret=ret)
    return ret


def notify_begin(remote_request_id, host, port):
    if not enabled():
        return {}
    meta = dict(getattr(_local, "meta", {}))
    meta.update(
        remote_request_id=remote_request_id,
        remote_host=host,
        remote_handshake_port=port,
        notify_id=uuid.uuid4().hex,
    )
    emit("notify_begin", meta)
    return meta
