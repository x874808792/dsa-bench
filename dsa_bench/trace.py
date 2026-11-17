"""Offline/local trace aggregation; no inferred cross-host transfer duration."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from .metrics import stats


def summarize_trace(paths, case_id=None):
    files = set()
    for path in paths:
        p = Path(path)
        files.update(p.rglob("*.jsonl") if p.is_dir() else [p] if p.is_file() else [])
    stages = defaultdict(list)
    ranks = defaultdict(lambda: defaultdict(list))
    profiles = defaultdict(list)
    bytes_by_path = Counter()
    seen_bytes = set()
    seen_files = set()
    coverage = set()
    dropped = 0
    unmatched = 0
    invalid = 0
    count = 0
    for p in sorted(files):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen_files:
            continue
        seen_files.add(digest)
        file_drop = 0
        role = p.name.split("-")[0]
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                invalid += 1
                continue
            file_drop = max(file_drop, r.get("dropped", 0))
            ids = [r.get("request_id", ""), *r.get("request_ids", [])]
            if case_id and not any(case_id in str(x) for x in ids):
                unmatched += 1
                continue
            count += 1
            rr = r.get("role", role)
            rank = r.get("rank", "?")
            coverage.add(f"{rr}:{rank}")
            if "start_ns" in r and "end_ns" in r and r.get("status", "ok") == "ok":
                dt = (r["end_ns"] - r["start_ns"]) / 1e6
                if dt < 0:
                    invalid += 1
                    continue
                stages[r["event"]].append(dt)
                ranks[f"{rr}:{rank}"][r["event"]].append(dt)
            if r.get("event") == "PULL_BYTES":
                key = tuple(
                    r.get(k)
                    for k in (
                        "session_id",
                        "rank",
                        "request_id",
                        "generation",
                        "layer",
                        "first",
                        "tokens",
                        "member",
                        "path",
                        "batch",
                        "sequence",
                        "mr_id",
                    )
                )
                if key not in seen_bytes:
                    bytes_by_path[r["path"]] += r["bytes"]
                    seen_bytes.add(key)
            for k, v in (r.get("profile") or {}).items():
                if type(v) in (float, int) and k.endswith("_us"):
                    profiles[k].append(v)
        dropped += file_drop

    def summary(v):
        return dict(stats(v), max=max(v) if v else None)

    roles = {v.split(":")[0] for v in coverage}
    return {
        "status": "UNAVAILABLE"
        if not count
        else "PARTIAL"
        if roles != {"P", "D"} or invalid or dropped
        else "COLLECTED",
        "case_id": case_id,
        "files": len(seen_files),
        "matched_events": count,
        "unmatched_events": unmatched,
        "coverage": sorted(coverage),
        "invalid_lines_or_intervals": invalid,
        "dropped_events_reported": dropped,
        "spans_ms": {k: summary(v) for k, v in stages.items()},
        "per_rank": {
            r: {k: summary(v) for k, v in s.items()} for r, s in ranks.items()
        },
        "sdk_profile_us": {k: summary(v) for k, v in profiles.items()},
        "bytes": dict(bytes_by_path),
        "note": "Host spans overlap; do not sum nested stages. REQUEST_KV_READY is publication-call time, not total transfer latency. Coverage lists observed ranks only; COLLECTED is not proof that every layer/event was captured. Dropped counts are file-wide. Remote files require collection/shared paths.",
    }
