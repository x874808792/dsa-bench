"""Single CLI, with machine-readable output separate from progress."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
import yaml
from . import __version__
from .config import load, SCENARIOS, template
from .reporting import render, save_csv


def parser():
    p = argparse.ArgumentParser(
        prog="dsa-bench", description="Native APC / Mooncake / KVAF inference benchmark"
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in (
        "init",
        "prepare",
        "doctor",
        "run",
        "plan",
        "report",
        "services",
        "install",
    ):
        s = sub.add_parser(name)
        if name not in ("report", "install"):
            s.add_argument("--config", default="bench.yaml")
        if name in ("init", "run"):
            s.add_argument("--scenario", choices=SCENARIOS)
        if name in ("doctor", "run", "report"):
            s.add_argument("--json", action="store_true")
        if name in ("run", "report"):
            display = s.add_mutually_exclusive_group()
            display.add_argument("--short", action="store_true")
            display.add_argument("--verbose", action="store_true")
        if name in ("plan", "run"):
            group = s.add_mutually_exclusive_group()
            group.add_argument("--dataset-seed", type=int)
            if name == "run":
                group.add_argument("--replay-plan", type=Path)
                s.add_argument(
                    "--replay-dataset",
                    type=Path,
                    help="replace plan prompts by aligned JSONL rows and warm the longest prefix per rank",
                )
            else:
                s.add_argument("--out", type=Path, required=True)

        if name == "run":
            for key in ("input", "output", "batch", "concurrency"):
                s.add_argument("--" + key)
            s.add_argument("--requests", type=int)
            s.add_argument("--repeat", type=int)
            s.add_argument("--timeout", type=float)
            s.add_argument("--trim", type=float)
            s.add_argument("--results")
        elif name == "services":
            s.add_argument(
                "action", choices=["start", "stop", "status", "proxy", "coordinator"]
            )
        elif name == "report":
            s.add_argument("path", type=Path)
            s.add_argument("--trace-path", action="append", default=[])
        elif name == "install":
            targets = s.add_mutually_exclusive_group(required=True)
            targets.add_argument("--ascend-root", type=Path)
            targets.add_argument("--kvaf-root", type=Path)
            s.add_argument("--connector", choices=["mooncake", "kvaf"])
            s.add_argument("--check", action="store_true")
            s.add_argument(
                "--mooncake-trace",
                action="store_true",
                help="install verified Mooncake LB trace probes",
            )
            s.add_argument(
                "--kvaf-metadata",
                action="store_true",
                help="install KVAF PD metadata trace probes",
            )
            s.add_argument("--restore", action="store_true")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        if a.command == "init":
            path = Path(a.config)
            if path.exists():
                raise ValueError(f"{path} exists; refusing to overwrite")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                yaml.safe_dump(template(a.scenario or "native-apc"), sort_keys=False)
            )
            print(path)
            return 0
        if a.command == "install":
            from .install import install

            if a.kvaf_root:
                from .install_kvaf import install_kvaf

                if a.connector or a.mooncake_trace or a.kvaf_metadata:
                    raise ValueError("--connector applies only to --ascend-root")
                print(install_kvaf(a.kvaf_root, restore=a.restore, check=a.check))
            else:
                if not a.connector:
                    raise ValueError("--ascend-root requires --connector")
                print(
                    install(
                        a.ascend_root,
                        a.connector,
                        restore=a.restore,
                        check=a.check,
                        mooncake_trace=a.mooncake_trace,
                        kvaf_metadata=a.kvaf_metadata,
                    )
                )
            return 0
        if a.command == "report":
            from .trace import summarize_trace

            paths = (
                [a.path] if a.path.is_file() else sorted(a.path.rglob("summary.json"))
            )
            if not paths:
                raise ValueError("no summary.json found")
            reports = []
            for path in paths:
                r = json.loads(path.read_text())
                if a.trace_path:
                    if r.get("config", {}).get("trace", {}).get("mode") == [
                        "mooncake-receive"
                    ]:
                        from .mooncake.report import report

                        d = r["topology"]["decode"]
                        r["kv_trace"] = report(
                            a.trace_path,
                            r["case_id"],
                            r.get("expected_requests"),
                            d["tp"] * d["pp"],
                        )
                    else:
                        r["kv_trace"] = summarize_trace(
                            a.trace_path,
                            case_id=r.get("case_id"),
                            modes=r.get("config", {}).get("trace", {}).get("mode"),
                        )
                reports.append(r)
                if not a.json:
                    print(render(r, a.verbose))
                    print("报告:", path)
            if a.json:
                print(json.dumps(reports, ensure_ascii=False))
            return 0
        overrides = {
            k: getattr(a, k, None)
            for k in (
                "scenario",
                "dataset_seed",
                "input",
                "output",
                "batch",
                "concurrency",
                "requests",
                "repeat",
                "timeout",
                "trim",
                "results",
            )
        }
        c = load(a.config, overrides if a.command in ("run", "plan") else None)
        if getattr(a, "replay_dataset", None):
            if not a.replay_plan:
                raise ValueError("--replay-dataset requires --replay-plan")
            c["_replay_dataset"] = a.replay_dataset
        if a.command == "plan" or getattr(a, "replay_plan", None):
            if c["data"]["length_policy"] != "preserve":
                raise ValueError("budget plan/replay requires length_policy: preserve")
            if a.command == "plan":
                import uuid
                from . import plan
                from .budget import discover
                from .workflows import api_headers

                if a.out.exists():
                    raise ValueError(f"plan output already exists: {a.out}")
                header, rows = asyncio.run(
                    discover(
                        c,
                        uuid.uuid4().hex,
                        api_headers(c),
                        lambda msg: print(msg, file=sys.stderr),
                    )
                )
                plan.write(a.out, header, rows)
                print(
                    json.dumps(
                        dict(path=str(a.out), **header, ranks=plan.rank_summary(rows)),
                        indent=2,
                    )
                )
                return 0
            c["_replay_plan"] = a.replay_plan
        if a.command == "prepare":
            from .runtime import prepare

            print(prepare(c))
            print(
                "将 bench.yaml、.bench/deployment.json 和 barrier.token 同步到 P/D，设置 DSA_BENCH_CONFIG 后启动 vLLM。"
            )
            return 0
        if a.command == "services":
            from .services import serve, manage

            if a.action in ("proxy", "coordinator"):
                serve(c, a.action)
            else:
                print(json.dumps(manage(c, a.action), indent=2))
            return 0
        from .doctor import check

        diagnostic = asyncio.run(check(c))
        if a.command == "doctor":
            print(json.dumps(diagnostic, ensure_ascii=False, indent=2))
            return 0 if diagnostic["ok"] else 1
        if not diagnostic["ok"]:
            print(json.dumps(diagnostic, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1
        for row in diagnostic["checks"]:
            if row.get("warning"):
                print("提示: " + row["warning"], file=sys.stderr)
        c["_preflight"] = diagnostic
        from .workflows import sweep

        def emit(text):
            print(text, file=sys.stderr, flush=True)

        def completed(report, directory):
            save_csv(directory / "metrics.csv", report)
            if not a.json:
                print(render(report, a.verbose), flush=True)
                print("报告:", directory / "summary.json", flush=True)

        root, index = asyncio.run(sweep(c, emit, completed))
        if a.json:
            print(
                json.dumps({"results": str(root), "cases": index}, ensure_ascii=False)
            )
        else:
            print("测试矩阵:", root / "index.json")
        return 1 if any(r["status"] == "FAILED" for r in index) else 0
    except KeyboardInterrupt:
        print("已取消；当前结果及错误状态已保留。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
