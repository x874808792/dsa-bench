"""Attribute Mooncake worker records to one case via producer metadata."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from ..metrics import stats
from .aggregate import summarize


def files(paths):
    found = set()
    for value in paths:
        path = Path(value)
        if path.is_dir():
            for pattern in ("mooncake-*.jsonl", "window-*.jsonl"):
                found.update(path.rglob(pattern))
        elif path.is_file():
            found.add(path)
    return sorted(found)


def offsets(paths):
    result = {}
    for path in files(paths):
        st = path.stat()
        result[(st.st_dev, st.st_ino)] = st.st_size
    return result


def report(paths, case, expected=None, workers=1, baseline=None, window=None):
    seen = {}
    problems = []
    if window:
        window.mkdir()
    for index, path in enumerate(files(paths)):
        with path.open("rb") as stream:
            st = os.fstat(stream.fileno())
            start = (baseline or {}).get((st.st_dev, st.st_ino), 0)
            if st.st_size < start:
                problems.append(f"Truncated trace: {path}")
                start = 0
            stream.seek(start)
            data = stream.read(st.st_size - start)
        if window and data:
            (window / f"window-{index}.jsonl").write_bytes(data)
        for line in data.splitlines():
            try:
                e = json.loads(line)
                if e.get("schema") != 1:
                    continue
                if (
                    not isinstance(e["ns"], int)
                    or not isinstance(e["seq"], int)
                    or not isinstance(e["event"], str)
                ):
                    raise ValueError("invalid event fields")
                key = (e["stream_id"], e["seq"])
                if seen.setdefault(key, e) != e:
                    problems.append(f"Conflicting record {key}")
            except (ValueError, KeyError, TypeError, AttributeError):
                problems.append(f"Invalid event in {path}")
    seqs = defaultdict(list)
    for stream, seq in seen:
        seqs[stream].append(seq)
    gaps = sum(max(v) - min(v) + 1 - len(v) for v in seqs.values())
    events = list(seen.values())

    def producer(e):
        return (e.get("run_id"), e.get("remote_engine_id"), e.get("remote_request_id"))

    def worker(e):
        return (e.get("run_id"), e["stream_id"], e.get("request_id"))

    def belongs(e):
        return str(e.get("request_id", "")).startswith(case + "-")

    mappings = {
        producer(e)
        for e in events
        if e["event"] == "proxy_route" and belongs(e) and all(producer(e))
    }
    groups = {
        worker(e)
        for e in events
        if e.get("request_id")
        and e["event"] != "proxy_route"
        and (
            case + "-" in str(e["request_id"])
            or (e["event"] == "receive_begin" and producer(e) in mappings)
        )
    }
    selected = [
        e
        for e in events
        if (e["event"] != "proxy_route" and worker(e) in groups)
        or (e["event"] == "proxy_route" and producer(e) in mappings)
    ]
    rows, tasks = summarize(selected)
    good = [r for r in rows if r["status"] == "OK" and r["mapping_status"] == "unique"]
    mapped = Counter(r["proxy_request_ids"] for r in good)
    for r in rows:
        r["rank"] = r["dp_rank_local"]
    names = (
        "kv_receive_total_ms",
        "kv_read_sum_ms",
        "queue_wait_sum_ms",
        "queue_wait_max_ms",
        "metadata_fetch_sum_ms",
        "transfer_prepare_sum_ms",
        "routing_dispatch_ms",
        "kv_postprocess_ms",
        "completion_notify_sum_ms",
        "completion_poll_wait_ms",
    )
    metrics = {k: stats([r[k] for r in good]) for k in names}
    complete = (
        bool(good)
        and len(good) == len(rows)
        and not gaps
        and not problems
        and all(n == workers for n in mapped.values())
        and (expected is None or len(mapped) == expected)
    )
    status = (
        "COLLECTED" if complete else "PARTIAL" if rows or mappings else "UNAVAILABLE"
    )
    if expected is not None and len(mapped) != expected:
        problems.append(f"Mapped successful requests {len(mapped)}/{expected}")
    group = dict(
        status=status,
        spans_ms=metrics,
        profile_us={},
        bandwidth_GB_s={},
        bytes={"D": sum(r["bytes"] for r in good)},
        read_call_count=sum(r["read_call_count"] for r in good),
        status_counts=dict(Counter(r["status"] for r in rows)),
        metadata_cache_hits=sum(r["metadata_cache_hits"] for r in good),
        metadata_cache_misses=sum(r["metadata_cache_misses"] for r in good),
    )
    group["cached_metadata_requests"] = sum(
        not r["metadata_cache_misses"] for r in good
    )
    group["cold_metadata_requests"] = len(good) - group["cached_metadata_requests"]
    ranks = sorted({f"D:{r['dp_rank_local']}" for r in good})
    return dict(
        status=status,
        coverage=ranks,
        dropped_events_reported=gaps,
        scenarios={"mooncake-receive": group},
        kv_receive_total_ms=metrics["kv_receive_total_ms"],
        spans_ms={},
        per_rank={
            rank: {
                k: stats([r[k] for r in good if f"D:{r['dp_rank_local']}" == rank])
                for k in names
            }
            for rank in ranks
        },
        receive_requests=rows,
        tasks=tasks,
        warnings=problems,
        logical_requests=len(mapped),
        unmapped_requests=sum(r["mapping_status"] != "unique" for r in rows),
        note="Mooncake 各耗时按 D worker 的有效请求汇总。READ 时间为同步调用累计耗时。 "
        + " ".join(problems),
    )
