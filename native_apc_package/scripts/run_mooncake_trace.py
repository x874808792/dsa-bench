#!/usr/bin/env python3
"""Capture only trace bytes appended while one benchmark command runs.

Use live D + proxy logs, with no other traffic. Never deletes/truncates source
logs, changes run IDs, or signals serving processes. --trace-file also accepts
/proc/PID/fd/FD for an unlinked but still-open trace file.
"""
import argparse
from collections import defaultdict
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_trace.report import summarize, write_csv


class Capture:
    def __init__(self, directories, files):
        self.directories = [Path(p) for p in directories]
        self.files = [Path(p) for p in files]
        self.handles = {}
        self.warnings = []

    def discover(self, baseline):
        paths = set(self.files)
        for directory in self.directories:
            if not directory.is_dir():
                raise ValueError(f"Trace directory not found: {directory}")
            paths.update(directory.rglob("mooncake-*.jsonl"))
        for path in sorted(paths):
            with path.open("rb") as probe:
                st = os.fstat(probe.fileno())
                key = (st.st_dev, st.st_ino)
                if key in self.handles:
                    continue
                offset = st.st_size if baseline else 0
                if offset:
                    probe.seek(offset - 1)
                    if probe.read(1) != b"\n":
                        raise ValueError(f"Partial trace record at start: {path}; retry when idle")
                handle = os.fdopen(os.dup(probe.fileno()), "rb")
                self.handles[key] = (handle, str(path), offset)

    def finish(self, out):
        try:
            self.discover(False)
        except (OSError, ValueError) as exc:
            self.warnings.append(str(exc))
        events, seen, manifests = [], {}, []
        for index, (handle, path, offset) in enumerate(self.handles.values()):
            st = os.fstat(handle.fileno())
            end = st.st_size
            manifests.append(dict(path=path, device=st.st_dev, inode=st.st_ino,
                                  start_byte=offset, end_byte=end))
            if end < offset:
                self.warnings.append(f"Trace truncated: {path}")
                continue
            handle.seek(offset)
            data = handle.read(end - offset)
            (out / f"window-{index}.jsonl").write_bytes(data)
            if len(data) != end - offset or (data and not data.endswith(b"\n")):
                self.warnings.append(f"Short/partial trace capture: {path}")
            for line in data.splitlines():
                try:
                    event = json.loads(line)
                    if (event["schema"] != 1 or not isinstance(event["stream_id"], str)
                            or not isinstance(event["seq"], int) or event["seq"] < 1
                            or not isinstance(event["ns"], int)
                            or not isinstance(event["event"], str)):
                        raise ValueError("Invalid event schema")
                    key = (event["stream_id"], event["seq"])
                    if key in seen:
                        if seen[key] != event:
                            self.warnings.append(f"Conflicting duplicate: {key}")
                        continue
                    seen[key] = event
                    events.append(event)
                except (ValueError, KeyError, TypeError) as exc:
                    self.warnings.append(f"Invalid trace record in {path}: {exc}")
        seqs = defaultdict(list)
        for event in events:
            seqs[event["stream_id"]].append(event["seq"])
        for sid, values in seqs.items():
            values.sort()
            if any(b != a + 1 for a, b in zip(values, values[1:])):
                self.warnings.append(f"Missing sequence within captured window: {sid}")
        return events, manifests

    def close(self):
        for handle, _, _ in self.handles.values():
            handle.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", action="append", default=[])
    parser.add_argument("--trace-file", action="append", default=[])
    parser.add_argument("--out", required=True, help="New output directory for this test")
    parser.add_argument("--expected-requests", type=int, required=True,
                        help="Expected logical requests; requires unique proxy mapping")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not (args.trace_dir or args.trace_file) or args.expected_requests < 1:
        parser.error("Supply live trace sources, positive expected requests and -- COMMAND")
    out = Path(args.out).resolve()
    for directory in args.trace_dir:
        if out.is_relative_to(Path(directory).resolve()):
            parser.error("Output must be outside live trace directories")
    capture = Capture(args.trace_dir, args.trace_file)
    try:
        capture.discover(True)
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        capture.close()
        parser.error(str(exc))
    start = time.time_ns()
    print(f"Trace capture started; output: {out}", flush=True)
    code = 1
    try:
        try:
            code = subprocess.call(command)
        except OSError as exc:
            capture.warnings.append(f"Benchmark could not start: {exc}")
        except KeyboardInterrupt:
            code = 130
            capture.warnings.append("Benchmark interrupted")
        events, files = capture.finish(out)
    finally:
        capture.close()
    rows, tasks, summary = summarize(events)
    warnings = capture.warnings
    if code:
        warnings.append(f"Benchmark exit code: {code}")
    if not rows:
        warnings.append("No D receive records; check trace enablement and live file paths")
    if summary["unmapped_requests"]:
        warnings.append("Missing/ambiguous proxy mappings; include the live proxy trace")
    # Count logical proxy requests once even when multiple TP workers receive KV.
    logical = {r["proxy_request_ids"] for r in rows if r["mapping_status"] == "unique"}
    if len(logical) != args.expected_requests:
        warnings.append(f"Expected {args.expected_requests} logical requests; found {len(logical)}")
    summary.update(
        capture_mode="bounded_append_window", benchmark_exit_code=code,
        expected_requests=args.expected_requests, logical_request_count=len(logical),
        run_ids=sorted({str(r["run_id"]) for r in rows}), warnings=warnings,
        valid_for_comparison=bool(rows) and not warnings and
        all(r["status"] in ("OK", "ZERO_TRANSFER") for r in rows))
    manifest = dict(start_wall_ns=start, end_wall_ns=time.time_ns(), command=command,
                    files=files, note="Byte boundaries; no cross-host timestamp subtraction. "
                    "Requires exclusive test traffic. Stream end is not required.")
    (out / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(out / "requests.csv", rows)
    write_csv(out / "tasks.csv", tasks)
    (out / "report.html").write_text('<!doctype html><meta charset="utf-8">'
        '<title>Mooncake trace window</title><h1>Mooncake trace window</h1><pre>'
        + html.escape(json.dumps(summary, indent=2)) + '</pre>')
    print(json.dumps(summary, indent=2))
    print(f"Trace report: {out / 'summary.json'}", flush=True)
    return (code if code > 0 else 128 - code) if code else (0 if summary["valid_for_comparison"] else 2)


if __name__ == "__main__":
    raise SystemExit(main())
