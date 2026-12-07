"""PD barrier runner with scheduler-output observation metrics.

No SSE chunk is counted as a token. Device execution times are not inferred.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
import uuid
from dsa_bench.client import has_output
from pathlib import Path

import httpx

from .protocol import BarrierError, make_manifest
from .metrics import summarize, write_reports
from .reporting import render_report, client_latency_summary


def lengths(text):
    result = tuple(int(v) for v in text.split(","))
    if not result or min(result) <= 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError(
            "use unique positive integers separated by commas"
        )
    return result


def load_prompts(path, count, length, tokenizer_path=None):
    tokenizer = None
    prompts = []
    with Path(path).open() as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ids = obj.get("prompt_token_ids")
            if ids is None:
                if not tokenizer_path:
                    raise BarrierError("text JSONL needs --tokenizer LOCAL_MODEL_DIR")
                if tokenizer is None:
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        tokenizer_path, local_files_only=True
                    )
                text = obj.get("prompt", obj.get("text"))
                if not isinstance(text, str):
                    raise BarrierError(
                        "JSONL requires prompt_token_ids, prompt or text"
                    )
                ids = tokenizer.encode(text, add_special_tokens=False)
            if (
                not isinstance(ids, list)
                or len(ids) < length
                or any(type(v) is not int or v < 0 for v in ids)
            ):
                raise BarrierError(
                    f"prompt {len(prompts)} must contain at least {length} valid token IDs"
                )
            prompts.append(ids[:length])
            if len(prompts) == count:
                break
    if len(prompts) != count:
        raise BarrierError(f"need {count} independent JSONL rows, got {len(prompts)}")
    return prompts


def validate_trace(state, events):
    e = state["epoch"]
    if not e or e["status"] != "COMPLETE":
        raise BarrierError("epoch did not complete")
    requests = e["manifest"]["requests"]
    release = [i for i, x in enumerate(events) if x["event"] == "BARRIER_RELEASED"]
    if len(release) != 1:
        raise BarrierError("exactly one release event required")
    ready, started, finished = {}, {}, set()
    for i, row in enumerate(events):
        event = row["event"]
        if event == "BARRIER_ABORTED":
            raise BarrierError("trace contains an abort")
        if event in {"D_KV_READY", "D_FIRST_SCHEDULED", "D_REQUEST_FINISHED"}:
            rid = row["request_id"]
            if (
                requests.get(rid) != row["decode_rank"]
                or row["prefill_rank"] != row["decode_rank"]
            ):
                raise BarrierError("trace rank mapping mismatch")
            if event == "D_KV_READY":
                if i >= release[0] or rid in ready:
                    raise BarrierError("invalid/duplicate KV ready event")
                ready[rid] = row
            elif event == "D_FIRST_SCHEDULED":
                if i <= release[0] or rid in started or rid not in ready:
                    raise BarrierError("invalid/duplicate first scheduling event")
                before = ready[rid]
                if row.get("source_clock_domain") != before.get(
                    "source_clock_domain"
                ) or row.get("source_timestamp_monotonic_ns", -1) < before.get(
                    "source_timestamp_monotonic_ns", 0
                ):
                    raise BarrierError("invalid local event clock order")
                started[rid] = row
            else:
                finished.add(rid)
    if (
        set(ready) != set(requests)
        or set(started) != set(requests)
        or finished != set(requests)
    ):
        raise BarrierError("trace is incomplete")
    return {
        "all_kv_ready_before_release": True,
        "all_first_schedules_after_release": True,
        "one_to_one_rank_mapping": True,
        "actual_first_scheduler_batch": sorted(
            {r.get("batch_size") for r in started.values()}
        ),
        "first_batch_target_met": all(
            r.get("batch_size") == e["manifest"]["batch"] for r in started.values()
        ),
        "worker_simultaneous_execution_verified": False,
        "full_layerwise_transfer_verified": False,
    }


async def run_case(a, input_tokens, output_tokens, batch):
    emit = getattr(a, "emit", print)
    count = a.dp_size * batch
    prompts = load_prompts(a.prompts_jsonl, count, input_tokens, a.tokenizer)
    manifest = make_manifest(
        uuid.uuid4().hex, a.dp_size, batch, input_tokens, output_tokens, a.timeout
    )
    eid = manifest["epoch_id"]
    if getattr(a, "epoch_id", None):
        manifest = make_manifest(
            a.epoch_id, a.dp_size, batch, input_tokens, output_tokens, a.timeout
        )
        eid = a.epoch_id
    result_dir = a.results / eid
    result_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": 2,
        "mode": "decode-barrier",
        "manifest": manifest,
        "status": "FAILED",
        "metric_source": "D Scheduler + coordinator + client usage",
        "decode_tpot": None,
        "decode_tps": None,
        "mtp_acceptance": None,
        "metrics_note": "Scheduler output observation metrics; no device execution timing is inferred.",
    }
    token = a.token_file.read_text().strip()
    control_headers = {"Authorization": "Bearer " + token}
    api_headers = {"Authorization": "Bearer " + a.api_key} if a.api_key else {}
    limits = httpx.Limits(
        max_connections=count + 16, max_keepalive_connections=count + 16
    )
    tasks = []
    created = False
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(a.timeout), limits=limits, trust_env=False
    ) as client:

        async def control(path, data=None):
            kwargs = {"headers": control_headers, "timeout": 5.0}
            if data is None:
                response = await client.get(a.coordinator.rstrip("/") + path, **kwargs)
            else:
                response = await client.post(
                    a.coordinator.rstrip("/") + path, json=data, **kwargs
                )
            if response.is_error:
                raise BarrierError(
                    f"CONTROL_HTTP_{response.status_code} {path}: {response.text[:1000]}"
                )
            return response.json()

        async def request_one(rid, rank, prompt):
            payload = {
                "model": a.model,
                "prompt": prompt,
                "max_tokens": output_tokens,
                "min_tokens": output_tokens,
                "ignore_eos": True,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "cache_salt": rid,
                "request_id": rid,
                "kv_transfer_params": {
                    "benchmark_barrier": {"epoch_id": eid, "request_id": rid}
                },
            }
            output_events = []
            if getattr(a, "token_ids", False):
                payload["return_token_ids"] = True
            headers = dict(
                api_headers,
                **{
                    "X-Request-Id": rid,
                    "X-PD-Prefill-Rank": str(rank),
                    "X-PD-Decode-Rank": str(rank),
                },
            )
            start = time.monotonic()
            done = False
            usage = None
            first = None
            last = None
            async with client.stream(
                "POST",
                a.proxy.rstrip("/") + "/v1/completions",
                json=payload,
                headers=headers,
            ) as response:
                response.raise_for_status()
                if response.headers.get("X-PD-Prefill-Rank") != str(
                    rank
                ) or response.headers.get("X-PD-Decode-Rank") != str(rank):
                    raise BarrierError("proxy did not acknowledge exact P_i/D_i route")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        done = True
                        continue
                    obj = json.loads(raw)
                    if "error" in obj:
                        raise BarrierError(str(obj["error"]))
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices")
                    ids = choices[0].get("token_ids") if choices else None
                    if (
                        isinstance(ids, list)
                        and ids
                        and all(type(t) is int for t in ids)
                    ):
                        output_events.append([time.monotonic(), len(ids)])
                    if has_output(obj):
                        last = time.monotonic()
                        if first is None:
                            first = last
            if (
                not done
                or not usage
                or usage.get("prompt_tokens") != input_tokens
                or usage.get("completion_tokens") != output_tokens
            ):
                raise BarrierError(
                    f"{rid}: incomplete SSE or usage mismatch: {usage}, done={done}"
                )
            return {
                "request_id": rid,
                "status": "PASSED",
                "start": start,
                "end": time.monotonic(),
                "client_tpot_ms": (last - first) * 1000 / (output_tokens - 1)
                if last is not None and output_tokens > 1
                else None,
                "prefill_rank": rank,
                "decode_rank": rank,
                "usage": usage,
                "output_events": output_events,
                "client_ttft_ms": (first - start) * 1000 if first else None,
                "client_e2e_ms": (time.monotonic() - start) * 1000,
            }

        async def wait_status(allowed):
            deadline = time.monotonic() + a.timeout
            last = None
            last_emit = 0.0
            began = time.monotonic()
            while time.monotonic() < deadline:
                for task in tasks:
                    if task.done() and not task.cancelled() and task.exception():
                        raise task.exception()
                state = await control("/state")
                e = state["epoch"]
                if not e or e["manifest"]["epoch_id"] != eid:
                    raise BarrierError("coordinator epoch changed")
                progress = (e["status"], len(e["ready"]), len(e["finished"]))
                if progress != last or time.monotonic() - last_emit >= 5:
                    n = len(e["ready"])
                    bar = "#" * (20 * n // count) + "." * (20 - 20 * n // count)
                    emit(
                        f"[{e['status']:<10}] KV Ready [{bar}] {n}/{count} | Finished {len(e['finished'])}/{count} | elapsed={time.monotonic() - began:.1f}s",
                        flush=True,
                    )
                    last = progress
                    last_emit = time.monotonic()
                if e["status"] == "ABORTED":
                    raise BarrierError(e["reason"])
                if e["status"] in allowed:
                    if e["status"] != "PREPARING" or len(e["armed"]) == a.dp_size:
                        return state
                await asyncio.sleep(0.05)
            raise BarrierError("CLIENT_TIMEOUT")

        try:
            response = await client.get(
                a.proxy.rstrip("/") + "/pd/routing", headers=api_headers, timeout=5
            )
            response.raise_for_status()
            routing = response.json()
            if (
                routing.get("policy") != "explicit-endpoint-rank"
                or routing.get("backend_rank_headers") is not False
            ):
                raise BarrierError("proxy lacks explicit endpoint routing contract")
            for role in ("prefill", "decode"):
                entries = routing.get(role, [])
                if (
                    len(entries) != a.dp_size
                    or [r.get("rank") for r in entries] != list(range(a.dp_size))
                    or not all(r.get("available") for r in entries)
                ):
                    raise BarrierError(
                        f"{role} must have exactly {a.dp_size} available endpoints"
                    )
            state = await control("/state")
            if len(state["nodes"]) != a.dp_size:
                raise BarrierError(
                    "D barrier scheduler registration missing; check D startup hook"
                )
            block_sizes = {
                s
                for n in state["nodes"].values()
                for s in n["capacity"]["group_block_sizes"]
            }
            for size in block_sizes:
                if input_tokens % size:
                    raise BarrierError(
                        f"Phase 1 requires input aligned to all group block sizes; input={input_tokens} block={size}"
                    )
                signatures = {tuple(p[:size]) for p in prompts}
                if len(signatures) != count:
                    raise BarrierError(
                        f"prompts share their first KV block of {size} tokens; provide independent rows"
                    )
            report["prompt_sha256"] = [
                hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts
            ]
            report["routing"] = routing
            emit(
                f"\n场景: P DP{a.dp_size} ↔ D DP{a.dp_size}, BS={batch}, Input={input_tokens}, Output={output_tokens}",
                flush=True,
            )
            emit(
                "过程: 无 APC warmup；P Prefill → D KV Ready → 全局释放 → Decode",
                flush=True,
            )
            emit(
                "数据来源: D Scheduler + Coordinator 事件；客户端 token 数取自 usage。",
                flush=True,
            )
            await control("/epochs", manifest)
            created = True
            await wait_status({"PREPARING"})
            tasks = [
                asyncio.create_task(request_one(rid, rank, prompt))
                for (rid, rank), prompt in zip(manifest["requests"].items(), prompts)
            ]
            await wait_status({"READY"})
            await control("/release", {"epoch_id": eid})
            state = await wait_status({"COMPLETE"})
            report["requests"] = await asyncio.wait_for(
                asyncio.gather(*tasks), timeout=a.timeout
            )
            events = (await control("/events"))["events"]
            report["validation"] = validate_trace(state, events)
            # Drain is required before starting the next input/batch case.
            deadline = time.monotonic() + min(30, a.timeout)
            while any(n["drained_epoch"] != eid for n in state["nodes"].values()):
                if time.monotonic() > deadline:
                    raise BarrierError("DRAIN_TIMEOUT: restart D before another epoch")
                await asyncio.sleep(0.05)
                state = await control("/state")
            report["status"] = "PASSED"
            events = (await control("/events"))["events"]
            report["performance"] = summarize(
                manifest, events, getattr(a, "window_trim", 0.1)
            )
            report["client_latency"] = client_latency_summary(
                report.get("requests", [])
            )
            report["performance_status"] = (
                "AVAILABLE"
                if report["performance"]["batch_status"]
                in {"TARGET_MET", "TARGET_NOT_MET"}
                else "INCOMPLETE_TELEMETRY"
            )
            emit(
                "结果: PASS — barrier 正确性通过；BS 状态: "
                + report["performance"]["batch_status"],
                flush=True,
            )
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            emit(
                "\n*** BARRIER FAILED *** " + report["error"],
                file=sys.stderr,
                flush=True,
            )
            if created:
                try:
                    await control(
                        "/abort", {"epoch_id": eid, "reason": report["error"]}
                    )
                except Exception:
                    pass
            report["requests"] = [
                task.result()
                for task in tasks
                if task.done() and not task.cancelled() and task.exception() is None
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if (
                not created
                and getattr(a, "skip_capacity_insufficient", False)
                and isinstance(exc, BarrierError)
                and str(exc).startswith("CONTROL_HTTP_409 /epochs:")
                and "CAPACITY_INSUFFICIENT:" in str(exc)
            ):
                report["status"] = "SKIPPED_CAPACITY"
            elif not getattr(a, "return_errors", False) or isinstance(
                exc, (KeyboardInterrupt, asyncio.CancelledError)
            ):
                raise
        finally:
            if created:
                try:
                    report["coordinator"] = await control("/state")
                    events = (await control("/events"))["events"]
                    (result_dir / "events.jsonl").write_text(
                        "".join(json.dumps(e) + "\n" for e in events)
                    )
                except Exception as exc:
                    report["trace_fetch_error"] = str(exc)
            (result_dir / "summary.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )
            if getattr(a, "report_sink", None) is not None:
                a.report_sink.update(report)
            write_reports(result_dir, report)
            if not getattr(a, "quiet_report", False):
                emit(render_report(report), flush=True)
            emit(f"报告: {result_dir / 'summary.json'}", flush=True)
    return report
