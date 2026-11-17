"""CPU-only scheduler harness. Uses unmodified upstream remote promotion hooks.

Model execution, block allocator and transfer completion are explicit fakes.
These tests cannot prove NPU/DMA behavior or vLLM constructor compatibility.
"""

import copy
from enum import Enum
from types import SimpleNamespace as NS

from pd_barrier.gate import BarrierMixin
from fixtures import upstream_remote_hooks as hooks


class Status(Enum):
    WAITING = 1
    WAITING_FOR_REMOTE_KVS = 2
    RUNNING = 3
    PREEMPTED = 4
    FINISHED_ABORTED = 5
    FINISHED_STOPPED = 6


hooks.RequestStatus = Status
CAPACITY = {
    "group_block_sizes": [128, 128],
    "free_blocks": 100000,
    "watermark_blocks": 0,
    "max_num_seqs": 16,
    "max_model_len": 1048576,
    "token_budget": 4096,
    "lookahead_tokens": 3,
    "max_in_flight_tokens": 8,
}


class Bridge:
    def __init__(self, rank, epoch):
        self.rank, self.epoch = rank, copy.deepcopy(epoch)
        self.events = []
        self.error = None
        self.idle = True

    def read(self):
        return copy.deepcopy(self.epoch), self.error

    def emit(self, event, **fields):
        import time

        self.events.append(
            dict(
                event=event,
                clock_domain=f"fake-{self.rank}",
                timestamp_monotonic_ns=time.monotonic_ns(),
                **fields,
            )
        )

    def set_idle(self, idle, free):
        self.idle = idle

    def fail(self, reason):
        self.error = reason
        self.emit("ABORT", epoch_id=self.epoch["manifest"]["epoch_id"], reason=reason)


class Base(hooks.RemoteHooks):
    def __init__(self):
        self.requests = {}
        self.finished_recving_kv_req_ids = set()
        self.failed_recving_kv_req_ids = set()
        self.deferred_frees = []
        self.connector = object()
        self.needs_kv_cache_zeroing = False
        self.freed = []
        self.kv_cache_manager = NS(
            block_pool=NS(get_num_free_blocks=lambda: CAPACITY["free_blocks"]),
            cache_blocks=lambda *args: None,
            free=lambda r: self.freed.append(r.request_id),
        )

    def add_request(self, request):
        self.requests[request.request_id] = request

    def schedule(self, *args, **kwargs):
        scheduled = {}
        for request in list(self.requests.values()):
            if request.status == Status.WAITING:
                request.status = Status.WAITING_FOR_REMOTE_KVS
                request.num_computed_tokens = request.num_prompt_tokens
            elif request.status == Status.WAITING_FOR_REMOTE_KVS:
                if self._try_promote_blocked_waiting_request(request):
                    request.status = Status.RUNNING
                    scheduled[request.request_id] = 1
            elif request.status == Status.RUNNING:
                scheduled[request.request_id] = 1
        return NS(num_scheduled_tokens=scheduled)

    def finish_requests(self, ids, status):
        if isinstance(ids, str):
            ids = [ids]
        result = []
        for rid in ids:
            if rid in self.requests:
                r = self.requests[rid]
                delay = (
                    r.status == Status.WAITING_FOR_REMOTE_KVS
                    and rid not in self.finished_recving_kv_req_ids
                )
                r.status = status
                self._free_request(r, delay_free_blocks=delay)
                result.append(r)
        return result

    def _free_request(self, request, delay_free_blocks=False):
        if not delay_free_blocks:
            self._free_blocks(request)
        return None, None

    def _free_blocks(self, request):
        self.kv_cache_manager.free(request)
        del self.requests[request.request_id]

    def _drain_deferred_frees(self):
        self.deferred_frees.clear()


class FakeScheduler(BarrierMixin, Base):
    def __init__(self, bridge):
        Base.__init__(self)
        self._barrier_init(bridge, CAPACITY, Status)


def request(e, logical, engine_id=None):
    m = e["manifest"]
    return NS(
        request_id=engine_id or "cmpl-" + logical,
        num_prompt_tokens=m["input_tokens"],
        num_tokens=m["input_tokens"],
        sampling_params=NS(max_tokens=m["output_tokens"]),
        kv_transfer_params={
            "do_remote_prefill": True,
            "benchmark_barrier": {"epoch_id": m["epoch_id"], "request_id": logical},
        },
        status=Status.WAITING,
        num_computed_tokens=0,
        num_preemptions=0,
        output_token_ids=[],
    )
