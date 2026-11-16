"""Console rendering, progress semantics, subprocess and failure regressions."""
from __future__ import annotations

import argparse
import builtins
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_console import ConsoleSession, fields, parse_console_args, table, width


CONFIG = ("PD_NATIVE_APC_CONFIG mode=round-robin proxy=http://141.62.38.24:1999 model=glm "
          "logical_lanes=2 batch_sizes=(1, 2) prompt_tokens=8192 output_tokens=1024")
RESULT = ("PD_NATIVE_APC_RESULT mode=round-robin batch=1 requests=2 TPOT_avg_ms=22.397 "
          "TPOT_p50_ms=22.355 TPOT_p95_ms=23.733 TPOT_p99_ms=24.456 TTFT_p50_ms=160.293 "
          "TTFT_p99_ms=161.504 DecodeTPS_G/C=89.314/44.657 DecodeTPS_P99C=40.894 "
          "MTP_accept=0.147131% window_ms=22721.7 samples=2028")


class TTY(io.StringIO):
    def isatty(self):
        return True


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env_patch = mock.patch.dict(os.environ, {}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def options(self, **overrides):
        values = dict(display="plain", verbose=False, no_color=False,
                      log_file=str(Path(self.temp.name) / "console.log"))
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_fields_preserve_tuples_and_tps(self):
        self.assertEqual(fields(CONFIG)["batch_sizes"], "(1, 2)")
        self.assertEqual(fields(RESULT)["DecodeTPS_G/C"], "89.314/44.657")

    def test_pasted_style_log_becomes_sections_and_tables(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            print(CONFIG)
            print("PD_MTP_SOURCES urls=http://141.62.38.24:8090 expected_engines=2")
            print("[PD_PROGRESS] WAIT_PROXY_BEGIN")
            print("[PD_PROGRESS] WAIT_PROXY_DONE elapsed=0.0s")
            print("[PD_PROGRESS] PROMPTS_READY prompt_tokens=8192 elapsed=0.0s")
            print("[PD_PROGRESS] WARMUP_BEGIN batch=1 requests=2")
            print("CAPACITY_REQUEST_SUBMIT case=WARM-L1-DP0-R1 request_id=abc")
            print("PREFIX_WARMUP_DONE level=1 ok=2/2 cold=0 hit=2 unknown=0")
            print("[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2 output=1024")
            print("[PD_PROGRESS] MEASURE_DONE batch=1 completed=2 elapsed=24.0s")
            print(RESULT)
            print("PD_NATIVE_APC_SUMMARY_JSON /tmp/summary.json")
            ui.finish(0)
        text = out.getvalue()
        for expected in ("一、测试场景", "二、数据来源", "三、测试过程", "四、测试结果", "22.397", "89.314", "0.147131%"):
            self.assertIn(expected, text)
        self.assertNotIn("CAPACITY_REQUEST_SUBMIT", text)
        self.assertIn("CAPACITY_REQUEST_SUBMIT", Path(self.options().log_file).read_text())
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\r", text)

    def test_submission_does_not_advance_completion_progress(self):
        with ConsoleSession(self.options(), stream=io.StringIO()) as ui:
            print(CONFIG)
            print("[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2")
            done = ui.done
            print("CAPACITY_REQUEST_SUBMIT case=L1-DP0-R1")
            print("CAPACITY_REQUEST_SUBMIT case=L1-DP1-R1")
            print("CAPACITY_REQUEST_SUBMIT case=L1-DP1-R1")
            self.assertEqual(ui.done, done)
            self.assertEqual(len(ui.submitted), 2)
            self.assertIn("等待结果", ui.progress_line())
            self.assertNotIn("100%", ui.progress_line())

    def test_progress_finishes_only_on_last_level_result(self):
        with ConsoleSession(self.options(), stream=io.StringIO()) as ui:
            print(CONFIG)
            print("[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2")
            print(RESULT)
            self.assertLess(ui.done, ui.total)
            print("[PD_PROGRESS] MEASURE_BEGIN batch=2 requests=4")
            print(RESULT.replace("batch=1 requests=2", "batch=2 requests=4"))
            self.assertEqual(ui.done, ui.total)

    def test_failed_stage_never_becomes_complete(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            print(CONFIG)
            print("[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2")
            print("[PD_PROGRESS] LEVEL_FAILED batch=1 error=TimeoutError: request timed out")
            self.assertFalse(ui.active)
            self.assertLess(ui.done, ui.total)
            ui.finish(1)
        self.assertIn("错误 / ERROR", out.getvalue())
        self.assertIn("TimeoutError", out.getvalue())
        self.assertIn("测试失败", out.getvalue())

    def test_mtp_unavailable_visible_and_not_zero(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            message = "overlapping MTP engine labels across sources: 0,1"
            print("PD_MTP_UNAVAILABLE batch=1 reason=" + message)
            print("PD_MTP_UNAVAILABLE batch=1 reason=baseline metrics unavailable: " + message)
            self.assertEqual(ui.warning_count, 1)
            print(RESULT.replace("0.147131%", "unavailable"))
        self.assertIn("警告 / WARNING", out.getvalue())
        self.assertIn("A5_BENCH_PD_MTP_METRICS_URL", out.getvalue())
        self.assertIn("unavailable", out.getvalue())

    def test_unknown_diagnostics_not_silently_hidden(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out):
            print("Unexpected worker response: transport closed")
            print("CAPACITY_REQUEST_FAILED case=X status=error")
        self.assertIn("transport closed", out.getvalue())
        self.assertIn("CAPACITY_REQUEST_FAILED", out.getvalue())

    def test_no_color_tty_still_has_dynamic_progress(self):
        out = TTY()
        with ConsoleSession(self.options(display="pretty", no_color=True), stream=out, tick_seconds=0.01) as ui:
            print(CONFIG)
            print("[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2")
            time.sleep(0.04)
            ui.finish(0)
        self.assertIn("\r\x1b[2K", out.getvalue())
        self.assertNotIn("\x1b[1;", out.getvalue())

    def test_redirect_pretty_has_no_escape_codes(self):
        out = io.StringIO()
        with ConsoleSession(self.options(display="pretty"), stream=out) as ui:
            print(CONFIG)
            print("ERROR: bad endpoint")
            ui.finish(1)
        self.assertNotIn("\x1b", out.getvalue())

    def test_tty_error_is_red_warning_is_yellow(self):
        out = TTY()
        with ConsoleSession(self.options(display="pretty"), stream=out) as ui:
            print("ERROR: request failed")
            print("PD_MTP_UNAVAILABLE batch=1 reason=timeout")
        self.assertIn("\x1b[1;31m", out.getvalue())
        self.assertIn("\x1b[1;33m", out.getvalue())

    def test_heartbeat_stops_and_print_is_restored(self):
        original = builtins.print
        with ConsoleSession(self.options(), stream=io.StringIO(), tick_seconds=0.01) as ui:
            pass
        self.assertIs(builtins.print, original)
        self.assertFalse(ui.thread.is_alive())
        self.assertNotIn("A5_BENCH_CONSOLE_OWNER", os.environ)

    def test_exception_saved_to_log(self):
        out = io.StringIO()
        with self.assertRaises(RuntimeError):
            with ConsoleSession(self.options(), stream=out):
                raise RuntimeError("broken upstream")
        self.assertIn("broken upstream", out.getvalue())
        self.assertIn("Traceback", Path(self.options().log_file).read_text())

    def test_direct_stderr_error_is_highlighted_and_saved(self):
        out = io.StringIO()
        original = sys.stderr
        with ConsoleSession(self.options(), stream=out):
            sys.stderr.write("usage: benchmark\nbenchmark: error: invalid batch size\n")
        self.assertIs(sys.stderr, original)
        self.assertIn("错误 / ERROR", out.getvalue())
        self.assertIn("invalid batch size", Path(self.options().log_file).read_text())

    def test_multithreaded_submissions_and_diagnostic_log(self):
        with ConsoleSession(self.options(), stream=io.StringIO()) as ui:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda i: print(f"CAPACITY_REQUEST_SUBMIT case=R{i}"), range(32)))
            self.assertEqual(len(ui.submitted), 32)
        self.assertEqual(Path(self.options().log_file).read_text().count("CAPACITY_REQUEST_SUBMIT"), 32)

    def test_print_to_other_file_unchanged(self):
        other = io.StringIO()
        with ConsoleSession(self.options(), stream=io.StringIO()):
            print("do not capture", file=other)
        self.assertEqual(other.getvalue(), "do not capture\n")
        self.assertNotIn("do not capture", Path(self.options().log_file).read_text())

    def test_legacy_retains_raw_output(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with ConsoleSession(self.options(display="legacy")) as ui:
                print(RESULT)
                ui.finish(0)
        self.assertEqual(out.getvalue(), RESULT + "\n")

    def test_verbose_includes_raw_request_lines(self):
        out = io.StringIO()
        with ConsoleSession(self.options(verbose=True), stream=out):
            print("CAPACITY_REQUEST_SUBMIT case=X")
        self.assertIn("CAPACITY_REQUEST_SUBMIT", out.getvalue())

    def test_narrow_table_chinese_and_long_url_wrap(self):
        text = table(["指标", "来源"], [["MTP接受率", "http://141.62.38.24:8090/metrics"],
                                          ["中文", "多行\n文字"]], columns=40)
        self.assertTrue(all(width(line) <= 40 for line in text.splitlines()))

    def test_display_args_do_not_reach_benchmark_parser(self):
        options, remaining = parse_console_args(["--display", "plain", "--verbose", "--no-color",
                                                 "--pd-disag", "--input", "8192"])
        self.assertEqual(remaining, ["--pd-disag", "--input", "8192"])
        self.assertTrue(options.verbose)

    def test_sweep_subprocess_inherits_log_and_display(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT / "scripts")
            code = ("from benchmark_console import ConsoleSession, parse_console_args\n"
                    "o,_=parse_console_args([])\n"
                    "with ConsoleSession(o) as c:\n"
                    " print('CAPACITY_REQUEST_SUBMIT case=CHILD')\n"
                    " c.finish(0)\n")
            proc = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=10)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("\x1b", proc.stdout)
            self.assertNotIn("Native APC Benchmark", proc.stdout)
        self.assertIn("case=CHILD", Path(self.options().log_file).read_text())

    def test_load_balance_labels_are_logical_lanes(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            print(CONFIG.replace("mode=round-robin", "mode=load-balance"))
            self.assertEqual(ui.total, 10)
            self.assertFalse(ui.rank_mode)
        self.assertIn("客户端逻辑通道数", out.getvalue())

    def test_native_mode_uses_same_renderer(self):
        out = io.StringIO()
        with ConsoleSession(self.options(), stream=out) as ui:
            print("NATIVE_APC_CONFIG endpoint=http://localhost:8000 model=glm dp_size=8 levels=(1,) prompt_tokens=8192 output_tokens=1024")
            print("[PROGRESS] WAIT_MODEL_BEGIN")
            print("[PROGRESS] PREPARE_PROMPT_DONE elapsed=0.1s")
            print("[PROGRESS] MEASURE_BEGIN batch=1 requests=8 output_tokens=1024")
            self.assertEqual(ui.expected_requests, 8)
        self.assertIn("Native APC", out.getvalue())
        self.assertIn("服务端返回的 cached_tokens", out.getvalue())

    def test_real_cli_sweep_with_simulated_request_runner(self):
        # Exercise the real wrapper -> PD sweep -> child wrapper -> PD main.
        # Only the unavailable original benchmark request engine is simulated.
        project = Path(self.temp.name) / "project"
        scripts = project / "scripts"
        scripts.mkdir(parents=True)
        for name in ("benchmark_native_apc.py", "benchmark_native_apc_pd.py",
                     "benchmark_native_apc_native.py", "pd_round_robin.py", "benchmark_console.py"):
            shutil.copy2(ROOT / "scripts" / name, scripts / name)
        config_text = ("A5_BENCH_BASE_URL=http://proxy:1999\n"
                       "A5_BENCH_PD_PREFILL_TOKENIZE_URL=http://p:8090\n"
                       "A5_BENCH_PD_DECODE_METRICS_URL=http://d:8090,http://d:8091\n"
                       "A5_BENCH_PD_MTP_METRICS_URL=http://d:8090\n"
                       "MAX_NUM_BATCHED_TOKENS=4096\nMTP_NUM_SPECULATIVE_TOKENS=3\n")
        (project / ".env").write_text(config_text)
        fixture = '''from pathlib import Path
from types import SimpleNamespace
class TestError(Exception): pass
def load_dotenv():
    return dict(line.split('=', 1) for line in (Path(__file__).parent.parent / '.env').read_text().splitlines() if '=' in line)
def simulate(config, **kw):
    print('PD_NATIVE_APC_CONFIG mode=load-balance proxy=http://proxy:1999 model=glm logical_lanes=2 batch_sizes=(1,) prompt_tokens=' + str(kw['expected_prompt_tokens']) + ' output_tokens=1024')
    print('PD_MTP_SOURCES urls=http://d:8090 expected_engines=2')
    print('[PD_PROGRESS] WAIT_PROXY_BEGIN')
    print('[PD_PROGRESS] WAIT_PROXY_DONE elapsed=0.0s')
    print('[PD_PROGRESS] PROMPTS_READY elapsed=0.0s')
    print('[PD_PROGRESS] WARMUP_BEGIN batch=1 requests=2')
    print('PREFIX_WARMUP_DONE level=1 ok=2/2 cold=0 hit=2 unknown=0')
    print('[PD_PROGRESS] MTP_BASELINE_BEGIN batch=1')
    print('[PD_PROGRESS] MTP_BASELINE batch=1 status=ok')
    print('[PD_PROGRESS] MEASURE_BEGIN batch=1 requests=2')
    print('CAPACITY_REQUEST_SUBMIT case=R0')
    print('CAPACITY_REQUEST_SUBMIT case=R1')
    print('[PD_PROGRESS] MEASURE_DONE batch=1 completed=2 elapsed=0.0s')
    print('[PD_PROGRESS] MTP_FINAL_BEGIN batch=1')
    print('[PD_PROGRESS] APC_VALIDATE_BEGIN batch=1')
    print('PD_NATIVE_APC_RESULT mode=load-balance batch=1 requests=2 TPOT_avg_ms=22.397 TPOT_p50_ms=22.355 TPOT_p95_ms=23.733 TPOT_p99_ms=24.456 TTFT_p50_ms=160.293 TTFT_p99_ms=161.504 DecodeTPS_G/C=89.314/44.657 DecodeTPS_P99C=40.894 MTP_accept=0.147131% window_ms=22721.7 samples=2028')
    print('[PD_PROGRESS] LEVEL_DONE batch=1 elapsed=0.0s')
    print('PD_NATIVE_APC_SUMMARY_JSON /simulated/summary.json')
    return Path('/simulated/summary.json')
def load_config():
    import benchmark_native_apc_pd as pd
    pd.run_pd_native_apc_benchmark = simulate
    return SimpleNamespace(base_url='http://proxy:1999', levels=(1,))
'''
        (scripts / "benchmark.py").write_text(fixture)
        log = project / "diagnostic.log"
        proc = subprocess.run([sys.executable, str(scripts / "benchmark_native_apc.py"),
                               "--pd-disag", "--pd-mode", "load-balance", "--input", "8192,131072",
                               "--output", "1024", "--batch-sizes", "1", "--display", "plain",
                               "--log-file", str(log)], cwd=project, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("测试组合 1/2", proc.stdout)
        self.assertIn("测试组合 2/2", proc.stdout)
        self.assertEqual(proc.stdout.count("四、测试结果汇总"), 2)
        self.assertNotIn("CAPACITY_REQUEST_SUBMIT", proc.stdout)
        self.assertNotIn("CONSOLE_RENDER_ERROR", log.read_text())
        self.assertEqual(log.read_text().count("CAPACITY_REQUEST_SUBMIT"), 4)
        self.assertEqual((project / ".env").read_text(), config_text)
        self.assertNotIn("\x1b", proc.stdout)

    def test_cli_unexpected_exception_and_interrupt_preserve_exit_code(self):
        for exception, code in (("RuntimeError('boom')", 1), ("KeyboardInterrupt()", 130)):
            with self.subTest(exception=exception):
                log = Path(self.temp.name) / f"exception-{code}.log"
                program = f'''
import sys, types
stub = types.ModuleType('benchmark')
stub.TestError = type('TestError', (Exception,), {{}})
stub.load_dotenv = lambda: {{}}
sys.modules['benchmark'] = stub
import benchmark_native_apc as entry
def fail(args): raise {exception}
entry._dispatch = fail
raise SystemExit(entry.main(['--display', 'plain', '--log-file', {str(log)!r}]))
'''
                proc = subprocess.run([sys.executable, "-c", program],
                                      env=dict(os.environ, PYTHONPATH=str(ROOT / "scripts")),
                                      text=True, capture_output=True, timeout=10)
                self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
                self.assertIn("错误 / ERROR", proc.stdout)
                self.assertNotIn("测试完成", proc.stdout)
                if code == 1:
                    self.assertIn("Traceback", log.read_text())


if __name__ == "__main__":
    unittest.main()
