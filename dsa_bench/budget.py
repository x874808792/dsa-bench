"""Discover rank assignments during real one-token warmups, then freeze the plan."""

import asyncio
import json
import os
import shutil
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path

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
    shared = os.environ.get("DSA_BENCH_ROUTE_DIR")
    if dp > 1 and not shared:
        raise ValueError("set DSA_BENCH_ROUTE_DIR on benchmark and vLLM API processes")
    root = Path(shared) if shared else None
    if root:
        root.mkdir(exist_ok=True, parents=True)
    # The unique case directory also prevents collisions between independent runs.
    with nullcontext(root) if root else TemporaryDirectory() as base:
        directory = Path(base) / case_id
        directory.mkdir(mode=0o700)
        try:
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
                            eligible = [
                                r for r in range(dp) if used[r] + cost <= budget
                            ]
                            if not eligible:
                                stop = dict(
                                    reason="next_request_does_not_fit",
                                    sample_id=row["sample_id"],
                                    reserved_tokens=cost,
                                )
                                break
                            i = len(rows)
                            ticket = directory / str(i)
                            if dp > 1:
                                ticket.write_text(
                                    json.dumps(dict(dp=dp, eligible=eligible))
                                )
                            task = asyncio.create_task(
                                request(
                                    http,
                                    endpoints(role)[0],
                                    c["model"],
                                    row["prompt_token_ids"],
                                    1,
                                    f"dsabudget-{case_id}-{i}-warm",
                                    headers=headers,
                                    salt=f"{case_id}-{i}",
                                    timeout=timeout,
                                    token_ids=c["metrics"]["token_ids"],
                                )
                            )
                            tasks.append(task)
                            if dp == 1:
                                rank = 0
                            else:
                                ack = ticket.with_suffix(".rank")
                                while not ack.exists():
                                    if task.done():
                                        result = task.result()
                                        raise ValueError(
                                            f"missing vLLM budget routing acknowledgement: {result.get('error') or 'check hook and shared directory'}"
                                        )
                                    await asyncio.sleep(0.01)
                                rank = int(ack.read_text())
                            if rank not in eligible:
                                raise ValueError(
                                    f"router returned ineligible rank {rank}"
                                )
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
                                raise ValueError(
                                    f"budget warmup failed: {result.get('error')}"
                                )
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            shutil.rmtree(directory)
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
