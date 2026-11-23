"""Stream-event Decode READ tracing; completion is never inferred from enqueue.

Diagnostic eager execution only. Graph replay bypasses Python hooks and must
not silently produce capture-only samples. No synchronization is added per Get.
"""

from collections import deque
import time

MAX_PENDING = 4096


class DecodeTrace:
    def __init__(self, sink, torch, device):
        self.sink, self.torch, self.device = sink, torch, device
        self.pending = deque()
        self.sequence = 0

    def read(self, original, args, kwargs, context):
        self.drain()
        if len(self.pending) >= MAX_PENDING:
            self.sink.emit(
                dict(
                    event="DECODE_TRACE_DROPPED",
                    scenario="decode-main-read",
                    status="error",
                    **context,
                )
            )
            return original(*args, **kwargs)
        # The framework uses the direct addresses/valid tensor overload.
        if len(args) != 7:
            raise RuntimeError(
                "Decode trace requires the verified seven-tensor batch_get contract"
            )
        torch = self.torch
        stream = kwargs.get("stream") or torch.npu.current_stream(self.device)
        if getattr(torch.npu, "is_current_stream_capturing", lambda: False)():
            raise RuntimeError(
                "decode-main-read tracing requires --enforce-eager; graph replay is not traced"
            )
        begin, end, copied = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(),
        )
        count = torch.empty_like(args[4], device="cpu", pin_memory=True)
        self.sequence += 1
        context = dict(context, read_id=self.sequence)
        start = time.monotonic_ns()
        try:
            begin.record(stream)
            result = original(*args, **kwargs)
            end.record(stream)
            # Snapshot the device scalar before a subsequent layer overwrites it.
            # The copy is outside the READ event interval, on the same stream.
            with torch.npu.stream(stream):
                count.copy_(args[4], non_blocking=True)
                copied.record(stream)
        except BaseException:
            self.sink.emit(
                dict(
                    event="DECODE_MAIN_READ_SUBMIT",
                    scenario="decode-main-read",
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                    status="error",
                    **context,
                )
            )
            raise
        self.sink.emit(
            dict(
                event="DECODE_MAIN_READ_SUBMIT",
                scenario="decode-main-read",
                start_ns=start,
                end_ns=time.monotonic_ns(),
                status="ok",
                **context,
            )
        )
        # Retain inputs/output until completion, including the asynchronous copy.
        token_bytes = args[6].numel() * args[6].element_size() // args[6].shape[0]
        self.pending.append((begin, end, copied, count, token_bytes, args, context))
        return result

    def drain(self, wait=False):
        while self.pending:
            begin, end, copied, count, token_bytes, keepalive, context = self.pending[0]
            if wait:
                copied.synchronize()
            elif not copied.query():
                break
            misses = int(count.item())
            elapsed = begin.elapsed_time(end) * 1000
            self.sink.emit(
                dict(
                    event="DECODE_MAIN_READ",
                    scenario="decode-main-read",
                    status="ok" if misses >= 0 else "error",
                    profile={"kernel_event_us": elapsed},
                    bytes=misses * token_bytes if misses >= 0 else None,
                    miss_tokens=misses,
                    byte_scope="remote_ddr_payload",
                    **context,
                )
            )
            self.pending.popleft()


def attach_decode(receiver, sink, rank):
    import torch

    policy = receiver.pool.policy
    collector = DecodeTrace(sink, torch, receiver.pool.device)
    active = []
    original_run = policy.run

    def run(layer, topk, metadata, local_layer=0):
        ids = [r for r, p in policy.plans.items() if p.decode]
        if metadata.num_prefills or local_layer or not ids:
            return original_run(layer, topk, metadata, local_layer)
        if not policy.only_decode:
            raise RuntimeError(
                "decode-main-read requires a pure Decode batch for attributable bytes"
            )
        active.append(
            dict(request_ids=ids, layer=receiver.pool.names[layer], rank=rank)
        )
        try:
            return original_run(layer, topk, metadata, local_layer)
        finally:
            active.pop()

    policy.run = run
    original_attention = policy.attention

    def attention(*args, **kwargs):
        if kwargs.get("full_graph", False):
            raise RuntimeError(
                "decode-main-read tracing requires --enforce-eager; graph replay is not traced"
            )
        return original_attention(*args, **kwargs)

    policy.attention = attention
    original_get = receiver.runtime.batch_get

    def batch_get(*args, **kwargs):
        if not active:
            return original_get(*args, **kwargs)
        with receiver.runtime.lock:
            return collector.read(original_get, args, kwargs, active[-1])

    receiver.runtime.batch_get = batch_get
    return collector
