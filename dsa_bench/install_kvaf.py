"""Reversible local KVAF instrumentation, independent of branch names."""

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .kvaf_patch import PATCH, PERSISTENT_WORKER_PATCH

FILES = (
    "runtime/src/cpu_pull_trace_context.h",
    "runtime/src/cpu_pull_urma.cc",
    "runtime/src/remote_pull_service.cc",
)
MANIFEST = ".dsa-bench-kvaf-install.json"


def digest(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def read(path):
    return path.read_bytes() if path.exists() else None


def write(path, data):
    if data is None:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_name(path.name + ".dsa-bench-tmp")
    try:
        tmp.write_bytes(data)
        if path.exists():
            tmp.chmod(path.stat().st_mode)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def install_kvaf(root, *, restore=False, check=False):
    root = Path(root).resolve()
    manifest = root / MANIFEST
    for rel in FILES:
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"unsafe KVAF path: {rel}")
    before = {rel: read(root / rel) for rel in FILES}
    record_bytes = read(manifest)
    if record_bytes is not None:
        record = json.loads(record_bytes)
        if record.get("version") != 1 or set(record.get("files", {})) != set(FILES):
            raise ValueError("unsupported KVAF installation record")
        after = {}
        for rel, item in record["files"].items():
            if digest(before[rel]) != item["after"]:
                raise ValueError(
                    f"{rel} changed after installation; refusing to overwrite edits"
                )
            original = (
                base64.b64decode(item["original"], validate=True)
                if item["original"] is not None
                else None
            )
            if digest(original) != item["before"]:
                raise ValueError(f"{rel}: backup checksum mismatch")
            after[rel] = original
        if not restore:
            return "KVAF trace patch already installed; no changes."
        new_record = None
    else:
        if restore:
            raise ValueError("no KVAF installation record to restore")
        if before[FILES[0]] is not None:
            raise ValueError(
                "KVAF trace header already exists without installation record; inspect existing patch"
            )
        if any(before[rel] is None for rel in FILES[1:]):
            raise ValueError("KVAF root must contain runtime/src CPU pull sources")
        # Apply only in staging: conflicts cannot partially modify the user's tree.
        with tempfile.TemporaryDirectory(prefix="dsa-bench-kvaf-") as directory:
            staging = Path(directory)
            for rel, data in before.items():
                (staging / rel).parent.mkdir(parents=True, exist_ok=True)
                if data is not None:
                    (staging / rel).write_bytes(data)
            try:
                result = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    cwd=staging,
                    input=(
                        PERSISTENT_WORKER_PATCH
                        if b"void StartWorker(std::uint64_t source_id)"
                        in before[FILES[2]]
                        else PATCH
                    ),
                    text=True,
                    capture_output=True,
                )
            except FileNotFoundError as exc:
                raise ValueError("git is required to install the KVAF patch") from exc
            if result.returncode:
                raise ValueError(
                    "KVAF source is incompatible with bundled patch; no files changed:\n"
                    + result.stderr
                )
            after = {rel: read(staging / rel) for rel in FILES}
        record = {
            "version": 1,
            "files": {
                rel: {
                    "before": digest(before[rel]),
                    "after": digest(after[rel]),
                    "original": base64.b64encode(before[rel]).decode()
                    if before[rel] is not None
                    else None,
                }
                for rel in FILES
            },
        }
        new_record = (json.dumps(record, indent=2) + "\n").encode()
    if check:
        return f"KVAF {'restore' if restore else 'install'} check passed; 3 files would change; no files written."
    if any(read(root / rel) != data for rel, data in before.items()):
        raise ValueError("KVAF sources changed during validation; retry")
    written = []
    try:
        for rel, data in after.items():
            write(root / rel, data)
            written.append(rel)
        write(manifest, new_record)
    except BaseException:
        for rel in reversed(written):
            write(root / rel, before[rel])
        write(manifest, record_bytes)
        raise
    return f"KVAF trace patch {'restored' if restore else 'installed'} (3 files). Rebuild and restart the K CPU service to activate this change."
