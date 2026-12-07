"""GLM TP1/PP1 KVAF admission estimates, in integer bytes per DP rank."""

import math
from bisect import bisect_right
from decimal import Decimal

GIB = 1 << 30
DEFAULTS = dict(
    utilization=0.9,
    block_size=128,
    extra_hot_tokens=128,
    lookahead_tokens=0,
    fill_policy="skip_no_fit",
)
REQUIRED = {"available_kv_gib", "kvaf_resident_kv", "kvaf_hot_kv"}
COMPONENTS = ("main_kv_bytes", "indexer_kv_bytes", "mtp_kv_bytes", "total_hbm_bytes")


def normalize(raw, dp):
    if (
        not isinstance(raw, dict)
        or not REQUIRED <= raw.keys()
        or raw.keys() - REQUIRED - DEFAULTS.keys()
    ):
        raise ValueError(
            "kvaf_budget requires available_kv_gib, kvaf_resident_kv, kvaf_hot_kv and known options only"
        )
    cfg = {**DEFAULTS, **raw}
    for key in (
        "kvaf_resident_kv",
        "kvaf_hot_kv",
        "block_size",
        "extra_hot_tokens",
        "lookahead_tokens",
    ):
        if type(cfg[key]) is not int or cfg[key] < int(key == "block_size"):
            raise ValueError(f"invalid kvaf_budget.{key}")
    if cfg["fill_policy"] not in ("first_no_fit", "skip_no_fit"):
        raise ValueError("invalid kvaf_budget.fill_policy")
    sizes = cfg["available_kv_gib"]
    if not isinstance(sizes, list):
        sizes = [sizes] * dp
    if len(sizes) != dp or any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in sizes
    ):
        raise ValueError(
            "available_kv_gib needs positive GiB scalar or one value per rank"
        )
    cfg["available_kv_gib"] = sizes
    u = cfg["utilization"]
    if type(u) not in (int, float) or not 0 < u <= 1 or min(capacities(cfg)) < 1:
        raise ValueError("invalid utilization or zero byte budget")
    return cfg


def capacities(cfg):
    return [
        int(Decimal(str(g * GIB)) * Decimal(str(cfg["utilization"])))
        for g in cfg["available_kv_gib"]
    ]


def estimate(row, cfg):
    prompt = len(row["prompt_token_ids"])
    block = cfg["block_size"]

    def align(n):
        return (n + block - 1) // block * block

    full = align(prompt + row["output_tokens"] + cfg["lookahead_tokens"])
    offloaded = prompt > cfg["kvaf_resident_kv"]
    main = align(cfg["kvaf_hot_kv"] + cfg["extra_hot_tokens"]) if offloaded else full
    parts = dict(
        main_kv_bytes=656 * 78 * main,
        indexer_kv_bytes=132 * 21 * full,
        mtp_kv_bytes=788 * full,
    )
    return dict(
        **parts,
        total_hbm_bytes=sum(parts.values()),
        offloaded=offloaded,
        main_kv_tokens=main,
        aligned_tokens=full,
    )


def histogram():
    return dict.fromkeys(
        (
            "<1K",
            "1K-4K",
            "4K-16K",
            "16K-32K",
            "32K-64K",
            "64K-128K",
            "128K-256K",
            "256K-512K",
            ">512K",
        ),
        0,
    )


def observe(hist, n):
    idx = bisect_right((1024, 4096, 16384, 32768, 65536, 131072, 262144, 524289), n)
    hist[list(hist)[idx]] += 1


def summarize(cfg, rows, *, verify=False):
    """Recompute for target deployment even when replaying an immutable v2 plan."""
    ranks = [
        dict(
            rank=i,
            budget_bytes=b,
            requests=0,
            offloaded_requests=0,
            **dict.fromkeys(COMPONENTS, 0),
        )
        for i, b in enumerate(capacities(cfg))
    ]
    hist = histogram()
    for row in rows:
        cost = estimate(row, cfg)
        if verify and row.get("kvaf") != cost:
            raise ValueError("plan KVAF request estimate mismatch")
        r = ranks[row["target_rank"]]
        r["requests"] += 1
        r["offloaded_requests"] += int(cost["offloaded"])
        for k in COMPONENTS:
            r[k] += cost[k]
        observe(hist, len(row["prompt_token_ids"]))
    for r in ranks:
        r["remaining_bytes"] = r["budget_bytes"] - r["total_hbm_bytes"]
        r["utilization"] = r["total_hbm_bytes"] / r["budget_bytes"]
        if r["remaining_bytes"] < 0:
            raise ValueError(
                f"rank {r['rank']} exceeds KVAF HBM budget: {r['total_hbm_bytes']} > {r['budget_bytes']} bytes"
            )
    total = {
        k: sum(r[k] for r in ranks)
        for k in (
            *COMPONENTS,
            "requests",
            "offloaded_requests",
            "budget_bytes",
            "remaining_bytes",
        )
    }
    total["utilization"] = total["total_hbm_bytes"] / total["budget_bytes"]
    return dict(ranks=ranks, total=total, selected_lengths=hist)
