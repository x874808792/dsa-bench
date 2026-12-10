"""Discover rank assignments during real one-token warmups, then freeze the plan."""

import asyncio
import json
import httpx

from . import kvaf_pools, plan, budget_cost as bc
from .client import request
from .config import endpoints


async def discover(c, case_id, headers, emit):
    role = c["topology"]["mixed"]
    dp = role["dp"]
    cfg = c["test"].get("kvaf_budget")
    ledger = kvaf_pools.Ledger(cfg) if cfg and "layout" in cfg else None
    budgets = (
        []
        if ledger
        else bc.capacities(cfg)
        if cfg
        else [c["test"]["rank_token_budget"]] * dp
    )
    tokens = [0] * dp
    skipped = 0
    scanned = bc.histogram()
    used = [0] * dp
    counts = [0] * dp
    rows = []
    timeout = c["test"]["timeout"]
    stop = {"reason": "dataset_exhausted"}
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=False,
        limits=httpx.Limits(max_connections=None),
    ) as http:
        tasks = []
        try:
            async with asyncio.timeout(timeout):
                for row in plan.candidates(c, scanned if cfg else None):
                    length = len(row["prompt_token_ids"]) + row["output_tokens"]
                    cost = length
                    if cfg and not ledger:
                        row["kvaf"] = bc.estimate(row, cfg)
                        cost = row["kvaf"]["total_hbm_bytes"]
                    if ledger:
                        reasons = [ledger.check(row, rank) for rank in range(dp)]
                        eligible = [
                            i for i, reason in enumerate(reasons) if reason is None
                        ]
                    else:
                        eligible = [
                            r for r in range(dp) if used[r] + cost <= budgets[r]
                        ]
                    if not eligible:
                        if cfg and cfg["fill_policy"] == "skip_no_fit":
                            skipped += 1
                            # Let pending warmups drain while scanning the tail of a large dataset.
                            await asyncio.sleep(0)
                            continue
                        stop = dict(
                            reason="next_request_does_not_fit",
                            sample_id=row["sample_id"],
                            reserved_tokens=length,
                            **(
                                {"pool_rejections": reasons}
                                if ledger
                                else {"required_bytes": cost}
                                if cfg
                                else {}
                            ),
                        )
                        break
                    i = len(rows)
                    ack = asyncio.get_running_loop().create_future() if dp > 1 else None
                    route_headers = dict(headers or {})
                    if ack is not None:
                        route_headers["X-DSA-Allowed-Ranks"] = json.dumps(
                            dict(dp=dp, eligible=eligible), separators=(",", ":")
                        )
                    task = asyncio.create_task(
                        request(
                            http,
                            endpoints(role)[0],
                            c["model"],
                            row["prompt_token_ids"],
                            1,
                            f"dsabudget-{case_id}-{i}-warm",
                            headers=route_headers,
                            route_ack=ack,
                            salt=f"{case_id}-{i}",
                            timeout=timeout,
                            token_ids=c["metrics"]["token_ids"],
                        )
                    )
                    tasks.append(task)
                    rank = 0
                    if ack is not None:
                        await asyncio.wait(
                            [task, ack], return_when=asyncio.FIRST_COMPLETED
                        )
                        if not ack.done():
                            result = task.result()
                            raise ValueError(
                                f"missing vLLM budget routing acknowledgement: {result.get('error') or 'check hook and middleware'}"
                            )
                        rank = ack.result()
                    if rank not in eligible:
                        raise ValueError(f"router returned ineligible rank {rank}")
                    # One decision is acknowledged and charged before admitting
                    # the next request. Previously routed warmups run concurrently.
                    row.update(target_rank=rank, rank_order=counts[rank])
                    rows.append(row)
                    counts[rank] += 1
                    tokens[rank] += length
                    if ledger:
                        error = ledger.check(row, rank, reserve=True)
                        if error:
                            raise ValueError(error)
                        emit(
                            f"[WARMUP] {row['sample_id']} → R{rank} {ledger.used[rank]['decode']}"
                        )
                        continue
                    used[rank] += cost
                    unit = "HBM bytes" if cfg else "tokens"
                    emit(
                        f"[WARMUP] {row['sample_id']} → R{rank}  {used[rank]}/{budgets[rank]} {unit}"
                    )
                for task in tasks:
                    result = await task
                    if result["status"] != "PASSED":
                        raise ValueError(f"budget warmup failed: {result.get('error')}")
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    if not rows:
        raise ValueError(f"no requests admitted: {stop}")
    header = dict(
        **plan.signature(c),
        dataset_seed=c["data"]["dataset_seed"],
        reserved_tokens_by_rank=tokens,
        requests_by_rank=counts,
        stop=stop,
    )
    if cfg:
        header.update(
            **(
                {"pool_summary": ledger.summary()}
                if ledger
                else {"kvaf_summary": bc.summarize(cfg, rows)}
            ),
            skipped_no_fit=skipped,
            scanned_lengths=scanned,
        )
    return dict(**header, plan_hash=plan.plan_hash(header, rows)), rows
