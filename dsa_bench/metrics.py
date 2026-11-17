"""Metric sources and scopes stay explicit across workflows."""

import json
import math
import re
from pd_barrier.metrics import percentile


def stats(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return dict(
        count=len(values),
        mean=sum(values) / len(values) if values else None,
        p50=percentile(values, 0.5),
        p95=percentile(values, 0.95),
        p99=percentile(values, 0.99),
    )


def client_summary(rows, trim=0.1):
    ok = [r for r in rows if r["status"] == "PASSED"]
    duration = max((r["end"] for r in rows), default=0) - min(
        (r["start"] for r in rows), default=0
    )
    observations = client_window(ok, trim)
    return {
        "observation_window": observations,
        "source": "client_sse_and_usage",
        "successful": len(ok),
        "failed": len(rows) - len(ok),
        "duration_seconds": duration,
        "output_tps": sum(r["usage"]["completion_tokens"] for r in ok) / duration
        if duration > 0
        else None,
        "e2e_ms": stats([r["client_e2e_ms"] for r in ok]),
        "ttft_ms": stats([r["client_ttft_ms"] for r in ok]),
        "tpot_ms": stats([r["client_tpot_ms"] for r in ok]),
        "tpot_note": "Per-request (last nonempty output - first nonempty output)/(usage output tokens - 1); SSE coalescing affects this observation, not device emission timing.",
    }


DRAFT = {"vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_draft_tokens_total"}
ACCEPT = {
    "vllm:spec_decode_num_accepted_tokens",
    "vllm:spec_decode_num_accepted_tokens_total",
}
SAMPLE = re.compile(r"^([^\s{]+)(?:\{(.*)\})?\s+([^\s]+)(?:\s+.*)?$")
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def parse_mtp(text):
    result = {}
    positions = {}
    for line in text.splitlines():
        match = SAMPLE.match(line)
        if not match:
            continue
        name, labels, raw = match.groups()
        per_position = name in {
            "vllm:spec_decode_num_accepted_tokens_per_pos",
            "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        }
        if name not in DRAFT | ACCEPT and not per_position:
            continue
        labels = tuple(
            sorted(
                (k, json.loads('"' + v + '"')) for k, v in LABEL.findall(labels or "")
            )
        )
        kind = "draft" if name in DRAFT else "accepted"
        key = (kind, labels)
        if not per_position and key in result:
            raise ValueError("duplicate MTP metric series")
        v = float(raw)
        if not math.isfinite(v) or v < 0:
            raise ValueError("invalid MTP counter")
        if per_position:
            if labels in positions:
                raise ValueError("duplicate per-position MTP series")
            positions[labels] = v
        else:
            result[key] = v
    grouped = {}
    for labels, v in positions.items():
        key = ("accepted", tuple((k, x) for k, x in labels if k != "position"))
        grouped[key] = grouped.get(key, 0) + v
    for key, v in grouped.items():
        result.setdefault(key, v)
    return result


async def snapshot(client, urls):
    if not urls:
        return None
    result = {}
    owners = {}
    for url in urls:
        response = await client.get(url + "/metrics")
        response.raise_for_status()
        series = parse_mtp(response.text)
        if not series:
            raise ValueError("no supported draft/accepted token counters")
        for key, value in series.items():
            if key in owners:
                raise ValueError(
                    "ambiguous duplicate MTP series across exporters; select disjoint endpoints"
                )
            owners[key] = url
            result[(url, key)] = value
    return result


def mtp_delta(before, after):
    note = "Prometheus token counter delta across the full measurement wave; includes other traffic, excludes APC warmup; not the trimmed Scheduler window."
    if not before or not after:
        return {
            "acceptance": None,
            "reason": "MTP counters unavailable",
            "source": "prometheus",
            "note": note,
        }
    if before.keys() != after.keys():
        return {
            "acceptance": None,
            "reason": "MTP series changed/restarted",
            "source": "prometheus",
            "note": note,
        }
    totals = {"draft": 0, "accepted": 0}
    groups = {}
    for key, a in after.items():
        diff = a - before[key]
        if diff < 0:
            return {"acceptance": None, "reason": "MTP counter reset", "note": note}
        kind = key[1][0]
        totals[kind] += diff
        groups.setdefault((key[0], key[1][1]), {})[kind] = diff
    if any(
        set(g) != {"draft", "accepted"} or not 0 <= g["accepted"] <= g["draft"]
        for g in groups.values()
    ):
        return {
            "acceptance": None,
            "reason": "unpaired/invalid MTP counters",
            "note": note,
        }
    return {
        "acceptance": totals["accepted"] / totals["draft"] if totals["draft"] else None,
        "draft_tokens": totals["draft"],
        "accepted_tokens": totals["accepted"],
        "source": "prometheus",
        "note": note,
        "reason": None if totals["draft"] else "no draft tokens in interval",
    }


def client_window(rows, trim=0.1):
    unavailable = {
        "status": "UNAVAILABLE",
        "reason": "missing/incomplete streamed token-ID counts",
        "tpot_ms": stats([]),
        "output_tps": None,
    }
    if not rows or any(
        sum(n for _, n in r.get("output_events", [])) != r["usage"]["completion_tokens"]
        for r in rows
    ):
        return unavailable
    start = min(r["output_events"][0][0] for r in rows)
    end = max(r["output_events"][-1][0] for r in rows)
    margin = (end - start) * trim
    start += margin
    end -= margin
    if end <= start:
        return unavailable
    samples = []
    tokens = 0
    for r in rows:
        for a, b in zip(r["output_events"], r["output_events"][1:]):
            if start <= a[0] < b[0] <= end and b[1] > 0:
                samples.append((b[0] - a[0]) * 1000 / b[1])
                tokens += b[1]
    return {
        "status": "AVAILABLE" if samples else "UNAVAILABLE",
        "source": "client_sse_token_ids",
        "window_start": start,
        "window_end": end,
        "trim_each_end": trim,
        "tpot_ms": stats(samples),
        "output_tokens": tokens,
        "output_tps": tokens / (end - start) if samples else None,
        "note": "Whole-wave client output-span window; gaps/overlap/P work may remain. Not Scheduler Decode TPS. Pooled normalized request/chunk intervals, not device token emission.",
    }
