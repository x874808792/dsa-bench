"""Small AST-located opt-in hooks; preserve unrelated source and refuse ambiguity."""

import ast
import difflib
import hashlib
import json
import os
from pathlib import Path

PLATFORM = "vllm_ascend/platform.py"
CONNECTOR = "vllm_ascend/distributed/kv_transfer/kvaf/pd/connector.py"
HOOK_PLATFORM = """    # DSA_BENCH_BEGIN
    if __import__("os").environ.get("DSA_BENCH_CONFIG"):
        from dsa_bench.runtime import configure as configure_dsa_bench
        configure_dsa_bench(vllm_config)
    # DSA_BENCH_END
"""
HOOK_CONNECTOR = """        # DSA_BENCH_BEGIN
        if __import__("os").environ.get("DSA_BENCH_CONFIG"):
            from pd_barrier.kvaf_observer import attach_receiver, attach_sender
            if self.is_producer:
                attach_sender(self.worker, pc.data_parallel_rank)
            else:
                attach_receiver(self.worker, pc.data_parallel_rank)
        # DSA_BENCH_END
"""


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patched(text, kind):
    if "# DSA_BENCH_BEGIN" in text:
        expected = HOOK_PLATFORM if kind == "platform" else HOOK_CONNECTOR
        if text.count(expected) != 1:
            raise ValueError("benchmark hook has changed; review source before install")
        return text
    tree = ast.parse(text)
    name = "_setup_worker_and_scheduler" if kind == "platform" else "bind_pd_backend"
    matches = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"exactly one {name} function required")
    fn = matches[0]
    args = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    if kind == "platform" and "vllm_config" not in args:
        raise ValueError("unsupported platform signature")
    if kind == "connector":
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        if (
            not {"pc"} <= names
            or not {"worker", "is_producer", "data_parallel_rank"} <= attrs
        ):
            raise ValueError("unsupported KVAF bind contract")
    lines = text.splitlines(keepends=True)
    # Upgrade precisely the known old imports/calls inside the selected function.
    imports = [
        n
        for n in fn.body
        if isinstance(n, ast.ImportFrom)
        and n.module in ("pd_barrier.integration", "pd_barrier.kvaf_observer")
    ]
    if imports:
        if len(imports) != 1:
            raise ValueError("ambiguous existing benchmark hook")
        imp = imports[0]
        idx = fn.body.index(imp)
        if idx + 1 >= len(fn.body):
            raise ValueError("incomplete old benchmark hook")
        nxt = fn.body[idx + 1]
        old = "".join(lines[imp.lineno - 1 : nxt.end_lineno])
        if kind == "platform":
            alias = imp.names[0].asname or imp.names[0].name
            expected = "from pd_barrier.integration import configure" + (
                f" as {alias}" if alias != "configure" else ""
            )
            if old.strip() != expected + "\n    " + alias + "(vllm_config)":
                raise ValueError("unrecognized old platform hook")
        elif (
            old.strip()
            != """from pd_barrier.kvaf_observer import attach_receiver, attach_sender
        if self.is_producer:
            attach_sender(self.worker, pc.data_parallel_rank)
        else:
            attach_receiver(self.worker, pc.data_parallel_rank)"""
        ):
            raise ValueError("unrecognized old connector hook")
        del lines[imp.lineno - 1 : nxt.end_lineno]
        text = "".join(lines)
        tree = ast.parse(text)
        fn = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        lines = text.splitlines(keepends=True)
    if any(isinstance(n, ast.Return) for n in fn.body):
        raise ValueError(
            "function has top-level return; hook placement requires review"
        )
    offset = fn.end_lineno
    if lines[offset - 1] and not lines[offset - 1].endswith("\n"):
        lines[offset - 1] += "\n"
    lines.insert(
        offset, "\n" + (HOOK_PLATFORM if kind == "platform" else HOOK_CONNECTOR)
    )
    result = "".join(lines)
    compile(result, "<patched>", "exec")
    return result


def install(root, connector, *, restore=False, check=False, mooncake_trace=False, kvaf_metadata=False):
    root = Path(root).resolve()
    manifest = root / ".dsa-bench-install.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    changes = []
    paths = [PLATFORM] + ([CONNECTOR] if connector == "kvaf" else [])
    from . import metadata_patch
    metadata_paths = [metadata_patch.BASE + n for n in metadata_patch.EDITS] if kvaf_metadata else []
    if metadata_paths and connector != "kvaf":
        raise ValueError("--kvaf-metadata requires --connector kvaf")
    paths.extend(metadata_paths)
    if mooncake_trace:
        from .mooncake.patch import CONNECTOR as moon_connector, instrument

        if connector != "mooncake":
            raise ValueError("--mooncake-trace requires --connector mooncake")
        paths.append(moon_connector)
    if restore:
        paths = list(previous)
    if restore and not paths:
        raise ValueError("no installation record to restore")
    for rel in paths:
        path = root / rel
        text = path.read_text()
        backup = path.with_name(path.name + ".before_dsa_bench")
        if restore:
            item = previous[rel]
            if sha(text) != item["after"]:
                raise ValueError(
                    f"{rel} changed after installation; refusing to overwrite edits"
                )
            new = backup.read_text()
            if sha(new) != item["before"]:
                raise ValueError("backup checksum mismatch")
        else:
            if rel in metadata_paths:
                if rel in previous and sha(text) == previous[rel]["after"]:
                    continue
                new = metadata_patch.instrument(path, text)
            elif mooncake_trace and rel == moon_connector:
                if rel in previous and sha(text) == previous[rel]["after"]:
                    continue
                new = instrument(path, text)
            else:
                new = patched(text, "platform" if rel == PLATFORM else "connector")
            if new == text:
                continue
            if backup.exists() and backup.read_text() != text:
                raise ValueError("existing backup differs; inspect previous install")
        changes.append((rel, path, backup, text, new))
    if check:
        return (
            "\n".join(
                "".join(
                    difflib.unified_diff(
                        old.splitlines(True),
                        new.splitlines(True),
                        fromfile=rel,
                        tofile=rel,
                    )
                )
                for rel, _, _, old, new in changes
            )
            or "Already installed; no changes."
        )
    # All files are parsed and validated before the first write.
    written = []
    try:
        for rel, path, backup, old, new in changes:
            if not restore:
                backup.write_text(old)
                backup.chmod(path.stat().st_mode)
                previous[rel] = {"before": sha(old), "after": sha(new)}
            tmp = path.with_suffix(".dsa-bench-tmp")
            tmp.write_text(new)
            tmp.chmod(path.stat().st_mode)
            os.replace(tmp, path)
            written.append((path, old))
        if restore:
            manifest.unlink()
        else:
            manifest.write_text(json.dumps(previous, indent=2) + "\n")
    except BaseException:
        for path, old in written:
            path.write_text(old)
        raise
    return f"{'Restored' if restore else 'Installed'} {len(changes)} file(s). Runtime semantic verification remains enabled."
