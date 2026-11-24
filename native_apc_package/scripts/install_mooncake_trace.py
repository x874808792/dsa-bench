#!/usr/bin/env python3
"""Install/revert a version-checked trace patch; no vLLM import needed."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

PACKAGE = Path(__file__).resolve().parents[1]
SPEC = json.loads((PACKAGE / "kv_trace/patch_spec.json").read_text())


def blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def patched_source(original):
    if blob_sha(original) != SPEC["upstream_blob"]:
        raise ValueError("Connector differs from verified RC2 commit " + SPEC["upstream_commit"]
                         + "; no files changed. Do not bypass this check.")
    text = original.decode("utf-8")
    for edit in SPEC["edits"]:
        if text.count(edit["old"]) != 1:
            raise ValueError("Patch anchor is not unique: " + edit["old"][:80])
        text = text.replace(edit["old"], edit["new"], 1)
    ast.parse(text)
    return text.encode("utf-8")


def install(root, check=False, restore=False):
    target = Path(root) / SPEC["path"]
    backup = target.with_suffix(".py.before_bench_trace")
    helper = target.with_name("mooncake_bench_trace.py")
    runtime = (PACKAGE / "kv_trace/runtime.py").read_bytes()
    ast.parse(runtime)
    current = target.read_bytes()
    if backup.exists():
        original = backup.read_bytes()
        expected = patched_source(original)
        if current not in (original, expected):
            raise ValueError("Connector changed since installation; refusing to overwrite.")
    else:
        original = current
        expected = patched_source(original)
    if helper.exists() and helper.read_bytes() != runtime:
        raise ValueError("Trace helper differs; refusing to overwrite.")
    if restore:
        if not backup.exists():
            raise ValueError("No trace backup found.")
        if not check:
            target.write_bytes(original)
            if helper.exists():
                helper.unlink()
            backup.unlink()
        return "RESTORE_CHECK_OK" if check else "RESTORED; restart P/D"
    if check:
        return "CHECK_OK"
    if not backup.exists():
        shutil.copy2(target, backup)
    helper.write_bytes(runtime)
    temporary = target.with_suffix(".py.trace_tmp")
    try:
        temporary.write_bytes(expected)
        shutil.copymode(target, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return "INSTALLED; restart P/D (trace remains off until environment is set)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ascend-root", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    try:
        print(install(args.ascend_root, args.check, args.restore))
    except (OSError, ValueError, SyntaxError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
