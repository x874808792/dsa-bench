"""Opt-in selection after Ascend has selected its ordinary scheduler class."""

from .protocol import BarrierError


def configure(vllm_config):
    import os

    if os.getenv("DSA_BENCH_CONFIG"):
        from dsa_bench.runtime import service_config

        c, runtime = service_config(os.environ["DSA_BENCH_CONFIG"])
        if not c["scenario"].endswith("barrier"):
            return
        kv = vllm_config.kv_transfer_config
        expected = (
            "PDKVoffloadConnector"
            if c["scenario"].startswith("kvaf")
            else "MooncakeConnectorV1"
        )
        if kv is None or kv.kv_connector != expected:
            raise BarrierError(f"scenario requires {expected}")
        if kv.kv_role == "kv_consumer" and expected == "MooncakeConnectorV1":
            kv.kv_connector_extra_config = dict(
                kv.kv_connector_extra_config or {}, benchmark_barrier=runtime["barrier"]
            )
    kv = vllm_config.kv_transfer_config
    if kv is None:
        return
    extra = getattr(kv, "kv_connector_extra_config", {}) or {}
    if kv.kv_connector == "PDKVoffloadConnector" and kv.kv_role == "kv_producer":
        return
    if kv.kv_connector == "PDKVoffloadConnector":
        from .kvaf_support import config

        if not config() or not config().get("barrier"):
            return
    elif "benchmark_barrier" not in extra:
        return
    if kv.kv_role != "kv_consumer" or kv.kv_connector not in {
        "MooncakeConnectorV1",
        "PDKVoffloadConnector",
    }:
        raise BarrierError(
            "barrier supports only MooncakeConnectorV1 or PDKVoffloadConnector kv_consumer"
        )
    p = vllm_config.parallel_config
    if any(
        getattr(p, name, 1) != 1
        for name in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
        )
    ):
        raise BarrierError("Phase 1 requires TP=PP=PCP=DCP=1 per P/D instance")
    c = vllm_config.scheduler_config
    supported = {
        "vllm.v1.core.sched.scheduler.Scheduler": "BarrierScheduler",
        "vllm.v1.core.sched.async_scheduler.AsyncScheduler": "BarrierAsyncScheduler",
        "vllm_ascend.core.recompute_scheduler.RecomputeScheduler": "BarrierRecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler": "BarrierAsyncRecomputeScheduler",
    }
    if c.scheduler_cls is None:
        name = (
            "vllm.v1.core.sched.async_scheduler.AsyncScheduler"
            if c.async_scheduling
            else "vllm.v1.core.sched.scheduler.Scheduler"
        )
    elif isinstance(c.scheduler_cls, str):
        name = c.scheduler_cls
    else:
        name = c.scheduler_cls.__module__ + "." + c.scheduler_cls.__name__
    if name.startswith("pd_barrier.schedulers."):
        return
    if name not in supported:
        raise BarrierError(f"unsupported scheduler: {name}")
    c.scheduler_cls = "pd_barrier.schedulers." + supported[name]
