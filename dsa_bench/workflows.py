"""Three execution workflows; immutable configuration and per-case artifacts."""

import asyncio
import json
import os
import time
import uuid
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import httpx
from .config import endpoints
from . import kvaf_pools, plan, budget_cost as bc
from .data import prepare
from .client import request
from .metrics import (
    client_summary,
    snapshot,
    mtp_delta,
    preemption_snapshot,
    preemptions,
)
from .trace import summarize_trace


def api_headers(c):
    key = os.getenv(c["api_key_env"], "")
    return {"Authorization": "Bearer " + key} if key else {}


def target(c, rank):
    role = c["topology"]["mixed"]
    urls = endpoints(role)
    return (
        (urls[0], {"X-data-parallel-rank": str(rank)})
        if role["routing"] == "header"
        else (urls[rank], {})
    )


async def plain_case(
    c,
    prompts,
    output,
    load,
    case_id,
    emit,
    client=None,
    report_sink=None,
    planned=None,
    already_warm=False,
    warm_indices=None,
):
    native = c["scenario"] == "native-apc"
    rows = []
    warnings = []

    async def execute(http):
        async def one(i, warm=False):
            rank = i // load if native and planned is None else None
            target_output = output
            if planned is not None:
                rank = planned[i]["target_rank"]
                target_output = planned[i]["output_tokens"]
            url, route = target(c, rank) if native else (c["proxy"]["url"], {})
            rid = f"{case_id}-" + ("W" if warm else "M") + str(i)
            r = await request(
                http,
                url,
                c["model"],
                prompts[i],
                1 if warm else target_output,
                rid,
                headers={**api_headers(c), **route},
                salt=f"{case_id}-r{rank}"
                if warm_indices is not None
                else f"{case_id}-{i}",
                timeout=c["test"]["timeout"],
                token_ids=c["metrics"]["token_ids"],
            )
            r["input_tokens"] = len(prompts[i])
            if planned is not None:
                r.update(
                    sample_id=planned[i]["sample_id"],
                    rank_order=planned[i]["rank_order"],
                    target_output_tokens=1 if warm else target_output,
                )
            if rank is not None:
                r["decode_rank"] = rank
                r["rank_source"] = (
                    "configured affinity; actual scheduler rank unverified"
                )
            return r

        warm_stats = {}
        if native and not already_warm:
            indices = range(len(prompts)) if warm_indices is None else warm_indices
            policy = "per-request" if warm_indices is None else "rank-longest-prefix"
            emit(f"[WARMUP] {policy} {len(indices)} 条")
            started = time.monotonic()
            warm = await asyncio.gather(*(one(i, True) for i in indices))
            warm_stats = {
                "warmup_stats": dict(
                    policy=policy,
                    requests=len(indices),
                    input_tokens=sum(len(prompts[i]) for i in indices),
                    elapsed_seconds=time.monotonic() - started,
                )
            }
            if any(r["status"] != "PASSED" for r in warm):
                return {
                    "status": "FAILED",
                    "error": "APC warmup failed",
                    "warmup": warm,
                    **warm_stats,
                    "requests": [],
                    "client": client_summary([]),
                    "warnings": warnings,
                    "batch_status": "UNAVAILABLE",
                }
        pre_before = (
            await preemption_snapshot(http, c["metrics"]["mtp_urls"])
            if planned is not None
            else None
        )
        before = None
        mtp_error = None
        try:
            before = await snapshot(http, c["metrics"]["mtp_urls"])
        except Exception as exc:
            mtp_error = str(exc)
        sem = asyncio.Semaphore(len(prompts) if native else load)
        done = 0

        async def measured(i):
            nonlocal done
            async with sem:
                started = time.monotonic()
                try:
                    r = await one(i)
                except asyncio.CancelledError:
                    rows.append(
                        {
                            "request_id": f"{case_id}-M{i}",
                            "status": "FAILED",
                            "error": "cancelled / case timeout",
                            "start": started,
                            "end": time.monotonic(),
                        }
                    )
                    raise
                rows.append(r)
                done += 1
                emit(
                    f"[MEASURING] 完成 {done}/{len(prompts)} | 失败 {sum(v['status'] != 'PASSED' for v in rows)}"
                )

        tasks = [asyncio.create_task(measured(i)) for i in range(len(prompts))]
        interrupted = None
        try:
            async with asyncio.timeout(c["test"]["timeout"]):
                pending = set(tasks)
                while pending:
                    finished, pending = await asyncio.wait(pending, timeout=5)
                    for task in finished:
                        task.result()
                    if pending:
                        emit(
                            f"[MEASURING] 完成 {done}/{len(prompts)} | 等待响应/并发槽位 {len(pending)}"
                        )
        except TimeoutError:
            interrupted = "CASE_TIMEOUT"
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if report_sink is not None:
                report_sink.update(
                    requests=rows,
                    client=client_summary(
                        rows, c["metrics"]["trim"], expected=len(prompts)
                    ),
                )
        pre_after = (
            await preemption_snapshot(http, c["metrics"]["mtp_urls"])
            if planned is not None
            else None
        )
        after = None
        try:
            after = await snapshot(http, c["metrics"]["mtp_urls"])
        except Exception as exc:
            mtp_error = str(exc)
        mtp = mtp_delta(before, after)
        if mtp_error:
            mtp["reason"] = mtp_error
        valid = (
            not interrupted
            and len(rows) == len(prompts)
            and all(r["status"] == "PASSED" for r in rows)
        )
        if interrupted:
            warnings.append(interrupted)
        apc = {}
        if native:
            counts = [
                (r.get("usage", {}).get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                )
                for r in rows
            ]
            valid_hits = len(rows) == len(prompts)
            for row, cached in zip(rows, counts):
                length = row.get("input_tokens")
                observed = (
                    type(cached) is int and length is not None and 0 <= cached <= length
                )
                row["uncached_tokens"] = length - cached if observed else None
                row["apc_verified"] = bool(
                    observed
                    and cached > 0
                    and length - cached <= c["apc"]["max_uncached"]
                )
                valid_hits &= row["apc_verified"]
            apc = {"observed_cached_tokens": counts, "verified": valid_hits}
            if planned is None:
                apc["minimum_cached_tokens"] = max(
                    1, len(prompts[0]) - c["apc"]["max_uncached"]
                )
            if not valid_hits:
                valid = False
                warnings.append(
                    "APC hit telemetry missing or insufficient: this is not a verified Native APC result"
                )
        return {
            "status": "PASSED" if valid else "FAILED",
            "requests": rows,
            "client": client_summary(
                rows,
                c["metrics"]["trim"],
                expected=len(prompts),
                preemptions=preemptions(pre_before, pre_after)
                if planned is not None
                else None,
            ),
            "mtp": mtp,
            **(
                {"wave_preemptions": preemptions(pre_before, pre_after)}
                if planned is not None
                else {}
            ),
            "warnings": warnings,
            "apc": apc,
            **warm_stats,
            "batch_status": "UNAVAILABLE" if native else "NOT_APPLICABLE",
            "scheduler_reason": "Scheduler step telemetry is not collected by this client workflow; concurrency is not actual BS",
        }

    if client is not None:
        return await execute(client)
    async with httpx.AsyncClient(
        timeout=c["test"]["timeout"],
        trust_env=False,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=256),
    ) as http:
        return await execute(http)


async def barrier_case(
    c, path, input_tokens, output, load, case_id, root, emit, report_sink=None
):
    from pd_barrier.runner import run_case

    a = SimpleNamespace(
        dp_size=c["topology"]["decode"]["dp"],
        prompts_jsonl=path,
        tokenizer=None,
        timeout=c["test"]["timeout"],
        results=root,
        token_file=Path(c["barrier"]["token_file"]),
        api_key=os.getenv(c["api_key_env"], ""),
        model=c["model"],
        proxy=c["proxy"]["url"],
        coordinator=c["barrier"]["url"],
        token_ids=c["metrics"]["token_ids"],
        window_trim=c["metrics"]["trim"],
        skip_capacity_insufficient=True,
        epoch_id=case_id,
        emit=lambda message, **kwargs: emit(message),
        quiet_report=True,
        return_errors=True,
        report_sink=report_sink,
    )
    r = await run_case(a, input_tokens, output, load)
    r["client"] = client_summary(
        r.get("requests", []), c["metrics"]["trim"], expected=load * a.dp_size
    )
    r["batch_status"] = r.get("performance", {}).get("batch_status", "UNAVAILABLE")
    return r


async def sweep(c, emit, completed):
    root = Path(c["results"]) / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    )
    root.mkdir(parents=True)
    snapshot_config = {k: v for k, v in c.items() if not k.startswith("_")}
    (root / "config.json").write_text(
        json.dumps(snapshot_config, ensure_ascii=False, indent=2) + "\n"
    )
    (root / "preflight.json").write_text(
        json.dumps(c.get("_preflight", {}), ensure_ascii=False, indent=2) + "\n"
    )
    index = []
    lb = c["scenario"].endswith("-lb")
    variable = c["data"]["length_policy"] == "preserve"
    levels = [None] if variable else c["test"]["concurrency" if lb else "batch"]
    try:
        for inp, out, level, repeat in product(
            c["test"].get("input", [None]),
            c["test"].get("output", [None]),
            levels,
            range(c["test"]["repeat"]),
        ):
            eid = uuid.uuid4().hex
            directory = root / eid
            directory.mkdir()
            metadata = {
                "schema_version": 1,
                "case_id": eid,
                "scenario": c["scenario"],
                "model": c["model"],
                "topology": c["topology"],
                "data_source": c["data"]["source"],
                "input_tokens": inp,
                "output_tokens": out,
                **({} if variable else {"concurrency" if lb else "batch": level}),
                "repeat": repeat + 1,
                "status": "FAILED",
                "config": snapshot_config,
                "benchmark_version": "1.0.0",
            }
            kvaf = c["test"].get("kvaf_budget")
            load_label = (
                "KVAF 逐池预算"
                if kvaf and "layout" in kvaf
                else f"KVAF HBM 预算 GiB={[round(n / bc.GIB, 3) for n in bc.capacities(kvaf)]}"
                if kvaf
                else f"每 Rank token 预算={c['test']['rank_token_budget']}"
                if variable
                else f"{'全局并发' if lb else '每 Rank 目标 BS'}={level}"
            )
            emit(
                f"场景: {c['scenario']} | 模型: {c['model']} | {load_label} | {c['data']['source']} | Input={inp or '原长'} Output={out or c['test'].get('output_range')}"
            )
            for role, r in c["topology"].items():
                emit(f"  {role}: DP{r['dp']} TP{r['tp']} PP{r['pp']}（配置声明）")
            moon_trace = "mooncake-receive" in c["trace"]["mode"]
            trace_paths = c["trace"]["paths"] or [c["trace"]["directory"]]
            baseline = None
            try:
                if moon_trace:
                    from .mooncake.report import offsets

                    baseline = offsets(trace_paths)
                planned = None
                already_warm = False
                warm_indices = None
                if variable:
                    from .budget import discover

                    if source := c.get("_replay_plan"):
                        header, planned = plan.replay(c, source)
                        if replacement := c.get("_replay_dataset"):
                            header, planned = plan.substitute_dataset(
                                c, header, planned, replacement
                            )
                        if header.get("warmup_policy") == "rank-longest-prefix":
                            warm_indices = plan.longest_prefix_indices(planned)
                    else:
                        header, planned = await discover(c, eid, api_headers(c), emit)
                        already_warm = True
                    if kvaf and "layout" in kvaf:
                        metadata["pool_summary"] = kvaf_pools.summarize(
                            kvaf, planned, warm_indices is not None
                        )
                    elif kvaf:
                        metadata["kvaf_summary"] = bc.summarize(kvaf, planned)
                    count = len(planned)
                    plan.write(directory / "plan.jsonl", header, planned)
                    metadata.update(
                        plan=header,
                        plan_file="plan.jsonl",
                        ranks=plan.rank_summary(planned),
                    )
                    emit(
                        f"[PLAN] seed={header['dataset_seed']} hash={header['plan_hash']} "
                        f"各 Rank 逻辑 tokens {header['reserved_tokens_by_rank']} | {directory / 'plan.jsonl'}"
                    )
                    prompts = [row["prompt_token_ids"] for row in planned]
                else:
                    role = "mixed" if c["scenario"] == "native-apc" else "decode"
                    count = (
                        c["test"]["requests"]
                        if lb
                        else level * c["topology"][role]["dp"]
                    )
                    prompts, path, hashes = prepare(c, count, inp, directory)
                    metadata["prompt_sha256"] = hashes
                metadata["expected_requests"] = count
                if c["scenario"].endswith("barrier"):
                    # Reuse runner's directory/epoch contract without exposing legacy CLI/env.
                    result = await barrier_case(
                        c, path, inp, out, level, eid, root, emit, report_sink=metadata
                    )
                else:
                    result = await plain_case(
                        c,
                        prompts,
                        out,
                        level,
                        eid,
                        emit,
                        report_sink=metadata,
                        planned=planned,
                        already_warm=already_warm,
                        warm_indices=warm_indices,
                    )
                metadata.update(result)
                if planned is not None:
                    metadata["ranks"] = plan.rank_summary(
                        planned, result.get("requests", [])
                    )
            except (Exception, asyncio.CancelledError) as exc:
                metadata.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
                if isinstance(exc, asyncio.CancelledError):
                    raise
            finally:
                if c["trace"]["mode"] != "off":
                    try:
                        if moon_trace:
                            from .mooncake.report import report

                            metadata["kv_trace"] = report(
                                trace_paths,
                                eid,
                                c["test"]["requests"],
                                c["topology"]["decode"]["tp"]
                                * c["topology"]["decode"]["pp"],
                                baseline,
                                directory / "mooncake-window",
                            )
                        else:
                            metadata["kv_trace"] = summarize_trace(
                                c["trace"]["paths"] or [c["trace"]["directory"]],
                                case_id=eid,
                                modes=c["trace"]["mode"],
                            )
                    except Exception as exc:
                        metadata.setdefault("warnings", []).append(
                            "Trace summary failed: " + str(exc)
                        )
                (directory / "summary.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
                )
                index.append(
                    {
                        "case_id": eid,
                        "scenario": c["scenario"],
                        "input": inp,
                        "output": out,
                        "load": level,
                        "status": metadata["status"],
                        "report": str(directory / "summary.json"),
                    }
                )
                completed(metadata, directory)
            if metadata["status"] == "FAILED":
                emit(
                    "测试失败，停止后续 case；处理错误后重新运行，避免复用未清理的 KV 状态。"
                )
                break
    finally:
        (root / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n"
        )
    return root, index
