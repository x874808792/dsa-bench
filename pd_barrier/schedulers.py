"""Runtime adapters for the verified vLLM / vLLM-Ascend RC2 API."""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import RequestStatus
from vllm_ascend.core.recompute_scheduler import (
    RecomputeScheduler,
    AsyncRecomputeScheduler,
)

from .client import RankBridge
from .gate import BarrierMixin
from .protocol import BarrierError
from .verify import verify_runtime


class RuntimeMixin(BarrierMixin):
    def __init__(self, *args, **kwargs):
        verify_runtime(Scheduler)
        super().__init__(*args, **kwargs)
        managers = self.kv_cache_manager.coordinator.single_type_managers
        # Full attention + MLA/indexer full-attention groups use these block
        # semantics. Refuse state/circular/sliding managers instead of guessing.
        if not managers or any(type(m) is not FullAttentionManager for m in managers):
            raise BarrierError(
                "unsupported KV manager layout: "
                + str([type(m).__name__ for m in managers])
            )
        if any(m.block_pool is not self.kv_cache_manager.block_pool for m in managers):
            raise BarrierError(
                "multiple independent block pools are not supported in Phase 1"
            )
        capacity = {
            "group_block_sizes": [m.block_size for m in managers],
            "free_blocks": self.kv_cache_manager.block_pool.get_num_free_blocks(),
            "watermark_blocks": self.kv_cache_manager.watermark_blocks,
            "max_num_seqs": self.max_num_running_reqs,
            "max_model_len": self.max_model_len,
            "token_budget": min(
                self.max_num_scheduled_tokens,
                self.scheduler_config.max_num_batched_tokens,
            ),
            "lookahead_tokens": max(
                self.num_lookahead_tokens,
                self.num_spec_tokens,
                self.num_prefill_lookahead,
            ),
            "max_in_flight_tokens": self.vllm_config.max_in_flight_tokens,
        }
        import os

        if os.getenv("DSA_BENCH_CONFIG"):
            from dsa_bench.runtime import service_config, digest

            declared, runtime = service_config(os.environ["DSA_BENCH_CONFIG"])
            capacity["benchmark_config_digest"] = digest(declared)
            capacity["benchmark_trace_mode"] = runtime["kv_trace"]
        from importlib.metadata import version, PackageNotFoundError

        for package in ("vllm", "vllm-ascend"):
            try:
                capacity[package + "_version"] = version(package)
            except PackageNotFoundError:
                capacity[package + "_version"] = "unknown"
        capacity["scheduler_class"] = type(self).__module__ + "." + type(self).__name__
        kvaf = (
            self.vllm_config.kv_transfer_config.kv_connector == "PDKVoffloadConnector"
        )
        if kvaf:
            from .kvaf_support import config, refresh

            cfg = dict(config()["barrier"])
            capacity["kvaf_rank"] = self.parallel_config.data_parallel_rank
            refresh(capacity)
        else:
            cfg = dict(
                self.vllm_config.kv_transfer_config.kv_connector_extra_config[
                    "benchmark_barrier"
                ]
            )
        # Each exposed endpoint is one actual EngineCore. For a native DP
        # launcher, use rank_base + global data_parallel_rank, never NPU ID.
        if "rank" not in cfg:
            cfg["rank"] = (
                int(cfg.get("rank_base", 0)) + self.parallel_config.data_parallel_rank
            )
        bridge = RankBridge(cfg, capacity)
        self._barrier_init(bridge, capacity, RequestStatus)
        print(
            f"PD_BARRIER_SCHEDULER_ACTIVE rank={bridge.rank} class={type(self).__name__} "
            f"capacity={capacity}",
            flush=True,
        )

    def shutdown(self):
        self._barrier.close()
        return super().shutdown()


class BarrierScheduler(RuntimeMixin, Scheduler):
    pass


class BarrierAsyncScheduler(RuntimeMixin, AsyncScheduler):
    pass


class BarrierRecomputeScheduler(RuntimeMixin, RecomputeScheduler):
    pass


class BarrierAsyncRecomputeScheduler(RuntimeMixin, AsyncRecomputeScheduler):
    pass
