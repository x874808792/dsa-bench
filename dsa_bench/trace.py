"""Scenario summaries with explicit source identity and local timing domains."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from .metrics import stats
from .metadata_report import summarize as summarize_metadata
from .trace_modes import TRACE_SCENARIOS, trace_scenarios

IDENTITY = ("region_id", "region_epoch", "source_id", "sequence", "mr_id")
CONTEXT = (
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


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def identity(row):
    values = tuple(row.get(k) for k in IDENTITY)
    return values if all(type(v) is int and v > 0 for v in values) else None


def scenario(row):
    if row.get("scenario") in TRACE_SCENARIOS:
        return row["scenario"]
    if row.get("event", "").startswith("DECODE_MAIN_READ"):
        return "decode-main-read"
    if row.get("path") == "cpu" or row.get("event") in ("CPU_PULL_TOTAL", "K_CPU_PULL"):
        return "pd-main-store"
    if row.get("path") == "npu" or row.get("event") == "NPU_PULL":
        return "pd-npu-receive"
    return "shared"


def parse_k(line):
    if "CPU_PULL_PROFILE mode=batch " not in line:
        return None
    fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
    row = dict(event="K_CPU_PULL", scenario="pd-main-store", role="K", path="cpu")
    try:
        row["status"] = "ok" if int(fields["status"]) == 0 else "error"
        row["bytes"] = int(fields["bytes"])
        for key in (
            "region_id",
            "region_epoch",
            "source_id",
            "sequence",
            "profile_id",
            "batch",
        ):
            if key in fields:
                row[key] = int(fields[key])
        row["mr_id"] = int(fields["mr"])
        row["profile"] = {
            k: float(fields[k])
            for k in ("build_us", "post_us", "cq_wait_us", "total_us")
        }
        row["profile"]["transfer_us"] = (
            row["profile"]["post_us"] + row["profile"]["cq_wait_us"]
        )
        if not all(finite(v) for v in row["profile"].values()) or row["bytes"] < 0:
            raise ValueError("invalid K sample")
    except (ValueError, KeyError, OverflowError) as exc:
        raise ValueError("invalid CPU_PULL_PROFILE line") from exc
    return row


def summary(values):
    return dict(stats(values), max=max(values) if values else None)


def summarize_trace(paths, case_id=None, modes=None):
    selected = trace_scenarios(modes) if modes is not None else TRACE_SCENARIOS
    files = set()
    for path in paths:
        p = Path(path)
        files.update(
            (x for x in p.rglob("*") if x.suffix in (".jsonl", ".log", ".txt"))
            if p.is_dir()
            else [p]
            if p.is_file()
            else []
        )
    rows, seen_files, seen_rows = [], set(), set()
    dropped = invalid = 0
    for p in sorted(files):
        content = p.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest in seen_files:
            continue
        seen_files.add(digest)
        file_drop = 0
        for line in content.decode("utf-8", errors="replace").splitlines():
            try:
                if line.lstrip().startswith("{"):
                    row = json.loads(line)
                else:
                    row = parse_k(line)
                    if row is None:
                        continue
                if not isinstance(row, dict) or not isinstance(row.get("event"), str):
                    raise ValueError("invalid trace record")
                drop = row.get("dropped", 0)
                if type(drop) is not int or drop < 0:
                    raise ValueError("invalid dropped count")
                file_drop = max(file_drop, drop)
                fingerprint = (
                    row.get("clock", str(p)),
                    json.dumps(row, sort_keys=True),
                )
                if fingerprint in seen_rows:
                    continue
                seen_rows.add(fingerprint)
                row.setdefault("role", p.name.split("-")[0])
                row["_file"] = str(p)
                rows.append(row)
            except (ValueError, TypeError):
                invalid += 1
        dropped += file_drop
    # Correlate through actual SDK identity, never arrival order or local batch number.
    contexts = defaultdict(dict)
    for row in rows:
        key = identity(row)
        if key and row.get("request_id") and row.get("role") != "K":
            signature = tuple(row.get(k) for k in CONTEXT)
            contexts[key][signature] = row
    payloads = defaultdict(set)
    k_variants = defaultdict(set)
    for row in rows:
        key = identity(row)
        if key and row["event"] == "PULL_BYTES" and row.get("status", "ok") == "ok":
            if type(row.get("bytes")) is int:
                payloads[key].add(row["bytes"])
        if key and row["event"] == "K_CPU_PULL":
            k_variants[key].add(
                json.dumps(
                    {k: row.get(k) for k in ("status", "bytes", "profile")},
                    sort_keys=True,
                )
            )
    unlinked_k = ambiguous_k = 0
    k_seen = set()
    for row in rows:
        if row["event"] != "K_CPU_PULL":
            continue
        key = identity(row)
        matches = contexts.get(key, {})
        if len(matches) != 1 or len(k_variants[key]) > 1:
            unlinked_k += 1
            ambiguous_k += bool(matches)
            row["association"] = "ambiguous" if matches else "unmatched"
            continue
        if payloads[key] != {row["bytes"]}:
            unlinked_k += 1
            row["association"] = "missing_or_mismatched_bytes"
            continue
        parent = next(iter(matches.values()))
        for field in CONTEXT:
            if field in parent:
                row[field] = parent[field]
        row["association"] = "matched"
        # One actual READ per Ready sequence; copied logs must not add bytes twice.
        if key in k_seen:
            row["_duplicate"] = True
        k_seen.add(key)
    stages, profiles = defaultdict(list), defaultdict(list)
    ranks = defaultdict(lambda: defaultdict(list))
    groups = {
        s: {
            "spans_ms": defaultdict(list),
            "profile_us": defaultdict(list),
            "bandwidth_GB_s": defaultdict(list),
            "bytes": Counter(),
            "events": Counter(),
            "failed_events": 0,
        }
        for s in selected
    }
    coverage, bytes_by_path, seen_bytes = set(), Counter(), set()
    receive = defaultdict(lambda: {"begins": [], "ready": []})
    unmatched = count = errors = 0
    for row in rows:
        if not selected:
            break
        if row.get("_duplicate"):
            continue
        event = row["event"]
        if event in ("TRACE_END", "TRACE_CHECKPOINT"):
            continue
        sc = scenario(row)
        if sc != "shared" and sc not in selected:
            continue
        if row.get("role") == "K" and row.get("association") != "matched":
            # Unlinked logs cannot be assigned to a test case. Never guess.
            unmatched += 1
            continue
        ids = [row.get("request_id"), *(row.get("request_ids") or [])]
        ids = [str(x) for x in ids if x is not None]
        if case_id and (not ids or not all(case_id in x for x in ids)):
            unmatched += 1
            continue
        count += 1
        rank = f"{row.get('role', '?')}:{row.get('rank', '?')}"
        coverage.add(rank)
        group = groups.get(sc)
        if group:
            group["events"][event] += 1
        if row.get("status", "ok") != "ok":
            errors += 1
            if group:
                group["failed_events"] += 1
            continue
        if row.get("role") == "D" and event in (
            "REQUEST_RECEIVE_BEGIN",
            "REQUEST_KV_READY",
        ):
            key = tuple(
                row.get(k)
                for k in ("session_id", "clock", "rank", "request_id", "generation")
            )
            if all(x is not None for x in key):
                if event == "REQUEST_RECEIVE_BEGIN":
                    receive[key]["begins"].append(row.get("receive_begin_ns"))
                else:
                    receive[key]["ready"].append(
                        (row.get("end_ns"), row.get("transferred"))
                    )
        if "start_ns" in row or "end_ns" in row:
            a, b = row.get("start_ns"), row.get("end_ns")
            if not finite(a) or not finite(b) or b < a:
                invalid += 1
                continue
            dt = (b - a) / 1e6
            stages[event].append(dt)
            ranks[rank][event].append(dt)
            if group:
                group["spans_ms"][event].append(dt)
        profile = row.get("profile") or {}
        if not isinstance(profile, dict):
            invalid += 1
            continue
        for k, v in profile.items():
            if not k.endswith("_us"):
                continue
            if not finite(v):
                # A null event interval is an unavailable SDK measurement.
                invalid += 1
                continue
            if k == "kernel_event_us" and profile.get("kernel_event_error", 0) != 0:
                invalid += 1
                continue
            profiles[f"{sc}.{event}.{k}"].append(v)
            if group:
                group["profile_us"][f"{event}.{k}"].append(v)
        if event in ("PULL_BYTES", "K_CPU_PULL", "DECODE_MAIN_READ"):
            size = row.get("bytes")
            if type(size) is not int or size < 0:
                invalid += 1
                continue
            key = (
                event,
                tuple(row.get(k) for k in CONTEXT),
                row.get("read_id"),
                row.get("clock", row["_file"]) if event == "DECODE_MAIN_READ" else None,
            )
            if key in seen_bytes:
                continue
            seen_bytes.add(key)
            origin = "K" if event == "K_CPU_PULL" else "D"
            if group:
                group["bytes"][origin] += size
            if event != "K_CPU_PULL":
                bytes_by_path[row.get("path", "decode")] += size
            durations = (
                ("total_us", "transfer_us")
                if event == "K_CPU_PULL"
                else ("kernel_event_us",)
                if event == "DECODE_MAIN_READ"
                else ()
            )
            for metric in durations:
                value = profile.get(metric)
                if group and finite(value) and value > 0:
                    group["bandwidth_GB_s"][f"{event}.{metric}"].append(
                        size / value / 1000
                    )
    for sc, group in groups.items():
        ev = group["events"]
        complete = (
            ev["CPU_PULL_TOTAL"] > 0 and ev["K_CPU_PULL"] > 0
            if sc == "pd-main-store"
            else bool(group["profile_us"].get("NPU_PULL.kernel_event_us"))
            if sc == "pd-npu-receive"
            else bool(group["profile_us"].get("DECODE_MAIN_READ.kernel_event_us"))
        )
        group["status"] = (
            "UNAVAILABLE"
            if not ev
            else "COLLECTED"
            if complete and not group["failed_events"] and not invalid and not dropped
            else "PARTIAL"
        )
        for field in ("spans_ms", "profile_us", "bandwidth_GB_s"):
            group[field] = {k: summary(v) for k, v in group[field].items()}
        group["bytes"] = dict(group["bytes"])
        group["events"] = dict(ev)
    request_rows = []
    for key, markers in receive.items():
        record = dict(
            zip(("session_id", "clock", "rank", "request_id", "generation"), key)
        )
        record.update(status="INCOMPLETE", kv_receive_total_ms=None)
        begins, ready = markers["begins"], markers["ready"]
        if (
            begins
            and all(type(t) is int and t >= 0 for t in begins)
            and len(ready) == 1
        ):
            end, transferred = ready[0]
            start = min(begins)  # start_load_kv may replay a seed.
            if type(end) is int and end >= start and type(transferred) is bool:
                record["status"] = "OK" if transferred else "ZERO_TRANSFER"
                if transferred:
                    record["kv_receive_total_ms"] = (end - start) / 1e6
        request_rows.append(record)
    statuses = [g["status"] for g in groups.values()]
    return {
        "status": "UNAVAILABLE"
        if not count
        else "COLLECTED"
        if statuses and all(s == "COLLECTED" for s in statuses) and not errors
        else "PARTIAL",
        "case_id": case_id,
        "scenarios": groups,
        "files": len(seen_files),
        "matched_events": count,
        "kv_receive_total_ms": stats([r["kv_receive_total_ms"] for r in request_rows]),
        "receive_requests": request_rows,
        "metadata": summarize_metadata(rows, case_id, selected),
        "unmatched_events": unmatched,
        "coverage": sorted(coverage),
        "invalid_lines_or_intervals": invalid,
        "dropped_events_reported": dropped,
        "unlinked_k_samples": unlinked_k,
        "ambiguous_k_samples": ambiguous_k,
        "failed_events": errors,
        "spans_ms": {k: summary(v) for k, v in stages.items()},
        "per_rank": {
            r: {k: summary(v) for k, v in s.items()} for r, s in ranks.items()
        },
        "sdk_profile_us": {k: summary(v) for k, v in profiles.items()},
        "bytes": dict(bytes_by_path),
        "note": "Nested/overlapping spans must not be summed. K and D byte counts describe the same payload, not additional traffic. Bandwidth is per-operation effective bandwidth, not aggregate concurrent throughput. Device event intervals are not pure link time. COLLECTED means measurements exist, not complete layer/rank coverage. Unlinked K samples are excluded; collect K stderr plus P/D JSONL. Decode requires eager execution.",
    }
