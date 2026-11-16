"""Opt-in selection after Ascend has selected its ordinary scheduler class."""
from .protocol import BarrierError


def configure(vllm_config):
    kv = vllm_config.kv_transfer_config
    extra = getattr(kv, "kv_connector_extra_config", {}) or {}
    if "benchmark_barrier" not in extra:
        return
    if kv.kv_role != "kv_consumer" or kv.kv_connector != "MooncakeConnectorV1":
        raise BarrierError("Phase 1 supports only MooncakeConnectorV1 kv_consumer (bulk pull)")
    p = vllm_config.parallel_config
    if any(getattr(p, name, 1) != 1 for name in
           ("tensor_parallel_size", "pipeline_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size")):
        raise BarrierError("Phase 1 requires TP=PP=PCP=DCP=1 per P/D instance")
    c = vllm_config.scheduler_config
    supported = {
        "vllm.v1.core.sched.scheduler.Scheduler": "BarrierScheduler",
        "vllm.v1.core.sched.async_scheduler.AsyncScheduler": "BarrierAsyncScheduler",
        "vllm_ascend.core.recompute_scheduler.RecomputeScheduler": "BarrierRecomputeScheduler",
        "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler": "BarrierAsyncRecomputeScheduler",
    }
    if c.scheduler_cls is None:
        name = "vllm.v1.core.sched.async_scheduler.AsyncScheduler" if c.async_scheduling else "vllm.v1.core.sched.scheduler.Scheduler"
    elif isinstance(c.scheduler_cls, str):
        name = c.scheduler_cls
    else:
        name = c.scheduler_cls.__module__ + "." + c.scheduler_cls.__name__
    if name.startswith("pd_barrier.schedulers."):
        return
    if name not in supported:
        raise BarrierError(f"unsupported scheduler: {name}")
    c.scheduler_cls = "pd_barrier.schedulers." + supported[name]
