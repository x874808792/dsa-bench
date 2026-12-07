"""Discover rank assignments during real one-token warmups, then freeze the plan."""

import asyncio
import json
import httpx

from . import plan
from .client import request
from .config import endpoints


async def discover(c, case_id, headers, emit):
    role = c["topology"]["mixed"]
    dp = role["dp"]
    budget = c["test"]["rank_token_budget"]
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
                for row in plan.candidates(c):
                    cost = len(row["prompt_token_ids"]) + row["output_tokens"]
                    eligible = [r for r in range(dp) if used[r] + cost <= budget]
                    if not eligible:
                        stop = dict(
                            reason="next_request_does_not_fit",
                            sample_id=row["sample_id"],
                            reserved_tokens=cost,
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
                    used[rank] += cost
                    emit(
                        f"[WARMUP] {row['sample_id']} → R{rank}  {used[rank]}/{budget} tokens"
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
        reserved_tokens_by_rank=used,
        requests_by_rank=counts,
        stop=stop,
    )
    return dict(**header, plan_hash=plan.plan_hash(header, rows)), rows
