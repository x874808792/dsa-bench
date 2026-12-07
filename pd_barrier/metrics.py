"""Scheduler host observations; never infer device timing or SSE token counts."""

import csv
import html
import json
from collections import Counter


def percentile(values, q):
    if not values:
        return None
    v = sorted(values)
    x = (len(v) - 1) * q
    i = int(x)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (x - i)


def summarize(manifest, events, trim=0.1):
    if not 0 <= trim < 0.5:
        raise ValueError("invalid window trim")
    result = dict(
        metric_source="scheduler_output_observed",
        batch_status="UNAVAILABLE",
        global_decode_tps=None,
        per_rank={},
        warnings=[],
        mtp_acceptance=None,
        mtp_note="Draft acceptance counters not collected.",
        device_execution_timing=None,
        transfer_stage_timing=None,
        window_trim_each_end=trim,
        overall_tpot_observation_normalized_ms=dict(
            status="UNAVAILABLE",
            count=0,
            mean=None,
            p50=None,
            p90=None,
            p95=None,
            p99=None,
            aggregation="pooled_request_step_samples",
            window_scope=None,
            reason="incomplete rank telemetry or no observation samples",
        ),
    )
    groups, spans, domains = {}, {}, set()
    for rank in range(manifest["dp"]):
        rows = sorted(
            [
                e
                for e in events
                if e["event"] == "D_DECODE_STEP" and e["decode_rank"] == rank
            ],
            key=lambda e: e["step_seq"],
        )
        groups[rank] = rows
        totals = {rid: 0 for rid, r in manifest["requests"].items() if r == rank}
        first, last = {}, {}
        error = None
        prior = -1
        for seq, row in enumerate(rows, 1):
            stamp = row["source_timestamp_monotonic_ns"]
            if row["step_seq"] != seq or stamp < prior:
                error = "missing/duplicate step or nonmonotonic timestamp"
                break
            prior = stamp
            if set(row["counts"]) != set(row["deltas"]) or row["batch_size"] != len(
                row["counts"]
            ):
                error = "inconsistent batch counts"
                break
            for rid, count in row["counts"].items():
                delta = row["deltas"][rid]
                if rid not in totals or delta < 0 or count != totals[rid] + delta:
                    error = "nonconsecutive output counts"
                    break
                totals[rid] = count
                if delta:
                    first.setdefault(rid, stamp)
                    last[rid] = stamp
            domains.add(row.get("host_clock_domain"))
        if (
            error
            or not rows
            or any(v != manifest["output_tokens"] for v in totals.values())
        ):
            result["per_rank"][str(rank)] = {
                "status": "UNAVAILABLE",
                "reason": error or "incomplete output telemetry",
            }
        else:
            spans[rank] = (max(first.values()), min(last.values()))
    common = len(spans) == manifest["dp"] and len(domains) == 1 and None not in domains
    bounds = (
        max((v[0] for v in spans.values()), default=0),
        min((v[1] for v in spans.values()), default=0),
    )
    if not common:
        result["warnings"].append(
            "No verified common host clock or incomplete ranks: global TPS unavailable."
        )
    available = []
    overall_samples = []
    for rank, span in spans.items():
        start, end = bounds if common else span
        margin = (end - start) * trim
        start, end = start + margin, end - margin
        rows = groups[rank]
        pairs = [
            (a, b)
            for a, b in zip(rows, rows[1:])
            if start
            <= a["source_timestamp_monotonic_ns"]
            < b["source_timestamp_monotonic_ns"]
            <= end
        ]
        if end <= start or not pairs:
            result["per_rank"][str(rank)] = {
                "status": "UNAVAILABLE",
                "reason": "no complete observation intervals in window",
            }
            continue
        histogram = Counter(
            r["batch_size"]
            for r in rows
            if start <= r["source_timestamp_monotonic_ns"] <= end
        )
        tokens = 0
        samples = []
        for a, b in pairs:
            dt = (
                b["source_timestamp_monotonic_ns"] - a["source_timestamp_monotonic_ns"]
            ) / 1e6
            for rid, delta in b["deltas"].items():
                tokens += delta
                if delta and rid in a["counts"]:
                    samples.append(dt / delta)
        duration = (end - start) / 1e9
        value = dict(
            status="AVAILABLE",
            window_scope="common" if common else "rank-local",
            window_start_monotonic_ns=start,
            window_end_monotonic_ns=end,
            duration_seconds=duration,
            output_tokens_in_complete_intervals=tokens,
            decode_tps=tokens / duration,
            target_batch=manifest["batch"],
            batch_target_met=set(histogram) == {manifest["batch"]},
            batch_histogram_steps=dict(histogram),
            target_batch_step_fraction=histogram[manifest["batch"]]
            / sum(histogram.values()),
            tpot_observation_normalized_ms=dict(
                mean=sum(samples) / len(samples) if samples else None,
                p50=percentile(samples, 0.5),
                p90=percentile(samples, 0.90),
                p95=percentile(samples, 0.95),
                p99=percentile(samples, 0.99),
            ),
        )
        value["mtp"] = mtp_summary([b for a, b in pairs])
        result["per_rank"][str(rank)] = value
        available.append(value)
        overall_samples.extend(samples)
    if len(available) == manifest["dp"]:
        if overall_samples and all(
            v["tpot_observation_normalized_ms"]["mean"] is not None for v in available
        ):
            result["overall_tpot_observation_normalized_ms"].update(
                status="AVAILABLE",
                count=len(overall_samples),
                mean=sum(overall_samples) / len(overall_samples),
                p50=percentile(overall_samples, 0.5),
                p90=percentile(overall_samples, 0.90),
                p95=percentile(overall_samples, 0.95),
                p99=percentile(overall_samples, 0.99),
                window_scope="common" if common else "rank-local",
                reason=None,
            )
        result["batch_status"] = (
            "TARGET_MET"
            if all(v["batch_target_met"] for v in available)
            else "TARGET_NOT_MET"
        )
        if common:
            result["global_decode_tps"] = sum(v["decode_tps"] for v in available)
    elif available:
        result["batch_status"] = "PARTIAL_TELEMETRY"
    if any(not v["batch_target_met"] for v in available):
        result["warnings"].append("未在测量窗口内持续达到目标 batch；性能数据已保留。")
    if len(available) == manifest["dp"]:
        mtps = [v["mtp"] for v in available]
        if all("draft_tokens" in m for m in mtps):
            draft = sum(m["draft_tokens"] for m in mtps)
            accepted = sum(m["accepted_tokens"] for m in mtps)
            result["mtp_acceptance"] = accepted / draft if draft else None
            result["mtp_draft_tokens"] = draft
            result["mtp_accepted_tokens"] = accepted
            result["mtp_note"] = (
                "各 Rank 测量窗口内 accepted/draft；按 token 数加权；"
                "剔除 grammar-invalid drafts；不含 bonus token。"
                if draft
                else "窗口内无 draft 验证，无法计算接受率"
            )
        else:
            result["mtp_note"] = "MTP 计数缺失或无效，不能汇总；详见各 Rank。"
    result["tpot_note"] = (
        "Adjacent scheduler-output interval / committed output tokens; MTP token emission times are unavailable. Percentiles describe normalized observation intervals."
    )
    return result


def mtp_summary(rows):
    if not rows or any("mtp_stats" not in row for row in rows):
        return dict(acceptance=None, reason="未采集 MTP 验证计数（旧版本遥测）")
    draft = accepted = 0
    for row in rows:
        for rid, counts in row["mtp_stats"].items():
            d, a = counts.get("draft"), counts.get("accepted")
            if (
                rid not in row["counts"]
                or type(d) is not int
                or type(a) is not int
                or not 0 <= a <= d
            ):
                return dict(acceptance=None, reason="MTP 计数无效")
            draft += d
            accepted += a
    return dict(
        acceptance=accepted / draft if draft else None,
        draft_tokens=draft,
        accepted_tokens=accepted,
        reason=None if draft else "窗口内无 draft 验证，无法计算接受率",
    )


def write_reports(directory, report):
    with (directory / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "status",
                "target_batch",
                "batch_target_met",
                "decode_tps",
                "duration_seconds",
                "reason",
            ],
            extrasaction="ignore",
        )
        w.writeheader()
        for rank, v in report.get("performance", {}).get("per_rank", {}).items():
            w.writerow(dict(rank=rank, **v))
    body = html.escape(json.dumps(report, ensure_ascii=False, indent=2))
    (directory / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>PD benchmark</title><h1>Decode barrier metrics</h1><p>BS 未达标保留数据。计时来源：Scheduler host observation。</p><pre>'
        + body
        + "</pre>"
    )
