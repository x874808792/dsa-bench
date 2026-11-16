#!/usr/bin/env python3
"""Native APC benchmark entry point with optional PD-disaggregated mode.

Without --pd-disag, this is the existing Native APC runner (including its
original-benchmark-compatible Decode TPS calculation). With --pd-disag, it
runs the PD adapter with load-balance, dp-rank or round-robin routing.

The original runner implementation is kept in benchmark_native_apc_native.py
so existing imports/tests can continue to use the public module name.
"""
from __future__ import annotations

import sys
import traceback
from typing import Sequence

def _requested_pd_mode(raw):
    for i, arg in enumerate(raw):
        if arg.startswith("--pd-mode="):
            return arg.split("=", 1)[1]
        if arg == "--pd-mode" and i + 1 < len(raw):
            return raw[i + 1]
    return None


if __name__ == "__main__" and _requested_pd_mode(sys.argv[1:]) == "decode-barrier":
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pd_barrier.runner import main as barrier_main
    raise SystemExit(barrier_main(sys.argv[1:]))

import benchmark_native_apc_native as _native  # type: ignore
from benchmark_console import ConsoleSession, parse_console_args

# Re-export all original runner symbols, including underscore-prefixed helpers
# used by the existing unit tests and downstream scripts.
for _name in dir(_native):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_native, _name)


def _dispatch(raw: list[str]) -> int:
    mode = _requested_pd_mode(raw) or (_native.bench.load_dotenv().get("A5_BENCH_PD_MODE") if "--pd-disag" in raw else None)
    if mode in {"round-robin", "dp-rank"}:
        raise ValueError("Phase 1 exposes load-balance and decode-barrier only")
    if mode == "decode-barrier":
        from pd_barrier.runner import main as barrier_main
        return barrier_main(raw)
    if "--pd-disag" in raw:
        from benchmark_native_apc_pd import main as pd_main  # type: ignore

        return pd_main(raw)
    if any(arg == "--pd-mode" or arg.startswith("--pd-mode=") for arg in raw):
        print("ERROR: --pd-mode requires --pd-disag", file=sys.stderr, flush=True)
        return 2
    return _native.main(raw)


def main(argv: Sequence[str] | None = None) -> int:
    options, raw = parse_console_args(list(sys.argv[1:] if argv is None else argv))
    with ConsoleSession(options) as console:
        try:
            console.env = _native.bench.load_dotenv()
            code = _dispatch(raw)
        except KeyboardInterrupt:
            console.alert("ERROR", "用户中断测试；已完成的结果保留，当前组可能不完整。")
            code = 130
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
        except Exception as exc:
            console.log.write(traceback.format_exc())
            console.alert("ERROR", f"{type(exc).__name__}: {exc}")
            code = 1
        if "--help" in raw or "-h" in raw:
            console.emit("\n回显选项：--display auto|pretty|plain|legacy  --verbose  --no-color  --log-file PATH")
        return console.finish(code)


if __name__ == "__main__":
    raise SystemExit(main())
