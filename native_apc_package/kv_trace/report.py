"""Offline request/worker-level report. Never subtract clocks across streams."""
import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import statistics


def duration(start, end):
    if start is None or end is None or end["ns"] < start["ns"]:
        return None
    return (end["ns"] - start["ns"]) / 1e6


def one(events, name):
    values = [e for e in events if e["event"] == name]
    return values[0] if len(values) == 1 else None


def pair(events, name):
    return duration(one(events, name + "_begin"), one(events, name + "_end"))


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def describe(values):
    values = [v for v in values if v is not None]
    return dict(count=len(values), mean=statistics.mean(values),
                p50=percentile(values, .5), p95=percentile(values, .95),
                p99=percentile(values, .99)) if values else dict(count=0)


def load_events(inputs, run_id=None):
    files = set()
    for name in inputs:
        path = Path(name)
        if path.is_dir():
            files.update(path.rglob("*.jsonl"))
        else:
            files.add(path)
    events, warnings, seen = [], [], {}
    for path in sorted(files):
        with path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    e = json.loads(line)
                    if e.get("schema") != 1 or "stream_id" not in e:
                        continue
                    if run_id is not None and e.get("run_id") != run_id:
                        continue
                    if not isinstance(e.get("ns"), int) or not isinstance(e.get("seq"), int):
                        raise ValueError("invalid timestamp/sequence")
                    key = (e["stream_id"], e["seq"])
                    if key in seen:
                        if seen[key] != e:
                            warnings.append(f"Conflicting duplicate {key}")
                        continue
                    seen[key] = e
                    events.append(e)
                except (ValueError, TypeError, KeyError) as exc:
                    warnings.append(f"{path}:{line_number}: {exc}")
    by_stream = defaultdict(list)
    for e in events:
        by_stream[e["stream_id"]].append(e)
    for sid, es in by_stream.items():
        seqs = sorted(e["seq"] for e in es)
        if seqs != list(range(1, max(seqs) + 1)):
            warnings.append(f"Missing sequence in stream {sid}")
        if not any(e["event"] == "stream_end" for e in es):
            warnings.append(f"No stream_end in {sid}; process may still be running")
    return events, warnings


def summarize(events):
    routes = defaultdict(list)
    groups = defaultdict(list)
    for e in events:
        if e["event"] == "proxy_route":
            routes[(e.get("run_id"), e.get("remote_engine_id"),
                    e.get("remote_request_id"))].append(e)
        elif e.get("request_id") and e["event"] != "producer_done_received" and not e["event"].startswith("proxy_"):
            groups[(e.get("run_id"), e["stream_id"], e["request_id"])].append(e)
    requests, tasks = [], []
    for (run_id, sid, rid), es in sorted(groups.items()):
        begin = one(es, "receive_begin")
        ready = one(es, "ready")
        reported = one(es, "reported")
        issues = []
        if begin is None:
            issues.append("missing_or_duplicate_receive_begin")
        if ready is None:
            issues.append("missing_or_duplicate_ready")
        if reported is None:
            issues.append("missing_or_duplicate_reported")
        total = duration(begin, ready)
        poll = duration(ready, reported)
        if total is None or poll is None:
            issues.append("invalid_or_missing_timeline")
        failed = any(e.get("failed") or e.get("ok") is False
                     for e in es if e["event"] not in ("notify_result",))
        ts = defaultdict(list)
        for e in es:
            if e.get("task_id"):
                ts[e["task_id"]].append(e)
        row = dict(run_id=run_id, stream_id=sid, request_id=rid,
                   remote_request_id=begin.get("remote_request_id") if begin else None,
                   remote_engine_id=begin.get("remote_engine_id") if begin else None,
                   local_engine_id=begin.get("local_engine_id") if begin else None,
                   tp_rank=begin.get("tp_rank") if begin else None,
                   dp_rank_local=begin.get("dp_rank_local") if begin else None,
                   pp_rank=begin.get("pp_rank") if begin else None,
                   kv_receive_total_ms=total, completion_poll_wait_ms=poll,
                   routing_dispatch_ms=duration(begin, one(es, "dispatch_end")),
                   bytes=0, read_call_count=0, task_count=len(ts))
        sums = defaultdict(float)
        waits, hits = [], []
        for tid, tes in ts.items():
            enqueue = one(tes, "enqueue")
            start = one(tes, "task_begin")
            wait = duration(enqueue, start)
            read_start = one(tes, "read_begin")
            read_end = one(tes, "read_end")
            read_ms = duration(read_start, read_end)
            skip = one(tes, "skip_read")
            cache = one(tes, "metadata_cache")
            if wait is None or one(tes, "pull_done") is None or one(tes, "task_end") is None:
                issues.append("incomplete_task:" + tid)
            if read_start is not None and read_ms is None:
                issues.append("incomplete_read:" + tid)
            if read_start is None and skip is None and not failed:
                issues.append("missing_read_or_skip:" + tid)
            if cache is not None:
                hits.append(bool(cache["hit"]))
            meta_ms = pair(tes, "metadata_fetch")
            if cache and not cache["hit"] and meta_ms is None:
                issues.append("incomplete_metadata:" + tid)
            prep_ms = pair(tes, "prepare")
            if read_start and prep_ms is None:
                issues.append("incomplete_prepare:" + tid)
            if read_start and cache is None:
                issues.append("missing_metadata_cache:" + tid)
            pull_done = one(tes, "pull_done")
            if (duration(begin, enqueue) is None or duration(start, pull_done) is None
                    or duration(pull_done, ready) is None):
                issues.append("invalid_task_timeline:" + tid)
            if not any(e["event"] == "notify_begin" for e in tes):
                issues.append("missing_notification:" + tid)
            task = dict(run_id=run_id, stream_id=sid, request_id=rid, task_id=tid,
                        queue_wait_ms=wait, metadata_fetch_ms=meta_ms if cache and not cache["hit"] else 0,
                        transfer_prepare_ms=prep_ms, kv_read_ms=read_ms,
                        bytes=read_start.get("bytes", 0) if read_start else 0,
                        remote_host=enqueue.get("remote_host") if enqueue else None,
                        remote_handshake_port=enqueue.get("remote_handshake_port") if enqueue else None,
                        metadata_cache_hit=cache["hit"] if cache else None)
            tasks.append(task)
            for key in ("queue_wait_ms", "metadata_fetch_ms", "transfer_prepare_ms", "kv_read_ms"):
                if task[key] is not None:
                    sums[key.replace("_ms", "_sum_ms")] += task[key]
            if wait is not None:
                waits.append(wait)
            row["bytes"] += task["bytes"]
            row["read_call_count"] += int(read_start is not None)
        if not ts and not any(e["event"] == "virtual" for e in es):
            issues.append("no_tasks")
        row.update({key: sums[key] for key in
                    ("queue_wait_sum_ms", "metadata_fetch_sum_ms",
                     "transfer_prepare_sum_ms", "kv_read_sum_ms")})
        row["queue_wait_max_ms"] = max(waits) if waits else None
        row["metadata_cache_hits"] = sum(hits)
        row["metadata_cache_misses"] = len(hits) - sum(hits)
        post = [e for e in es if e["event"].startswith("postprocess_")]
        row["kv_postprocess_ms"] = pair(post, "postprocess") if post else 0
        if post and row["kv_postprocess_ms"] is None:
            issues.append("incomplete_postprocess")
        notifies = defaultdict(list)
        for e in es:
            if e.get("notify_id"):
                notifies[e["notify_id"]].append(e)
        notify_ms = []
        notify_failed = 0
        for nes in notifies.values():
            value = pair(nes, "notify")
            result = one(nes, "notify_result")
            if value is None or result is None or not result.get("ok"):
                notify_failed += 1
            if value is not None:
                notify_ms.append(value)
        row["completion_notify_sum_ms"] = sum(notify_ms)
        row["notification_failures"] = notify_failed
        if notify_failed:
            issues.append("notification_incomplete_or_failed")
        mapping = routes.get((run_id, row["remote_engine_id"], row["remote_request_id"]), [])
        row["proxy_request_ids"] = ",".join(sorted({m["request_id"] for m in mapping}))
        row["proxy_attempt_ids"] = ",".join(sorted({str(m.get("attempt_id")) for m in mapping}))
        row["mapping_status"] = "unique" if len(mapping) == 1 else ("missing" if not mapping else "ambiguous")
        row["status"] = ("FAILED" if failed else "INCOMPLETE" if issues
                         else "ZERO_TRANSFER" if not row["read_call_count"] else "OK")
        row["issues"] = ";".join(sorted(set(issues)))
        requests.append(row)
    good = [r for r in requests if r["status"] == "OK"]
    metrics = {}
    for key in ("kv_receive_total_ms", "queue_wait_sum_ms", "queue_wait_max_ms",
                "metadata_fetch_sum_ms", "transfer_prepare_sum_ms", "kv_read_sum_ms",
                "kv_postprocess_ms", "completion_notify_sum_ms", "completion_poll_wait_ms"):
        metrics[key] = describe([r[key] for r in good])
    cold = [r for r in good if r["metadata_cache_misses"]]
    warm = [r for r in good if not r["metadata_cache_misses"]]
    summary = dict(unit="request per D worker; never summed across TP ranks",
                   counts=dict(Counter(r["status"] for r in requests)), metrics=metrics,
                   cold_metadata_requests=describe([r["kv_receive_total_ms"] for r in cold]),
                   cached_metadata_requests=describe([r["kv_receive_total_ms"] for r in warm]),
                   unmapped_requests=sum(r["mapping_status"] != "unique" for r in requests))
    return requests, tasks, summary


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="JSONL files or recursively scanned directories")
    p.add_argument("--run-id")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--strict", action="store_true", help="nonzero for incomplete/failed data or warnings")
    args = p.parse_args()
    events, warnings = load_events(args.inputs, args.run_id)
    requests, tasks, summary = summarize(events)
    if not requests:
        warnings.append("No D receive records found")
    runs = sorted({str(r["run_id"]) for r in requests})
    if len(runs) > 1:
        warnings.append("Multiple run IDs selected; use --run-id to avoid mixing workloads")
    summary.update(warnings=warnings, run_ids=runs,
                   valid_for_comparison=bool(requests) and not warnings and
                   all(r["status"] in ("OK", "ZERO_TRANSFER") for r in requests))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "requests.csv", requests)
    write_csv(out / "tasks.csv", tasks)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    table = "".join("<tr><td>" + html.escape(k) + "</td><td>" +
                    html.escape(json.dumps(v)) + "</td></tr>" for k, v in summary["metrics"].items())
    (out / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Mooncake KV trace</title>'
        "<h1>Mooncake KV trace</h1><p>Host timings, per request per D worker. "
        "Parallel task sums are not request latency.</p><pre>" +
        html.escape(json.dumps({k: v for k, v in summary.items() if k != "metrics"},
                               ensure_ascii=False, indent=2)) +
        "</pre><table border='1'><tr><th>Metric (ms)</th><th>Statistics</th></tr>" + table + "</table>")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if args.strict and not summary["valid_for_comparison"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
