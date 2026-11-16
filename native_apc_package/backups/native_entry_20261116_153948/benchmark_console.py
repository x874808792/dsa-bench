"""Dependency-free terminal presentation for Native APC's existing log events.

This module never changes requests, timing samples, metric values or scheduling.
Progress counts finished stages, not tokens or inferred device work. Full original
print output is appended to one diagnostic log shared by sweep subprocesses.
"""
from __future__ import annotations

import argparse
import builtins
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import traceback
import unicodedata


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FIELDS = re.compile(r"([A-Za-z_][A-Za-z0-9_/]*)=(.*?)(?=\s+[A-Za-z_][A-Za-z0-9_/]*=|$)")


def fields(message):
    return dict(FIELDS.findall(message))


def clean(value):
    return "".join(c for c in ANSI.sub("", str(value)) if c in "\n\t" or ord(c) >= 32).replace("\t", " ")


def width(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
               for c in clean(text))


def wrap(text, limit):
    rows, line, used = [], "", 0
    for char in clean(text):
        n = width(char)
        if char == "\n" or used + n > limit:
            rows.append(line)
            line, used = "", 0
        if char != "\n":
            line += char
            used += n
    rows.append(line)
    return rows


def table(headers, rows, columns=96):
    """Wrap cells by display width, including Chinese and long URLs."""
    data = [[clean(c) for c in row] for row in [headers, *rows]]
    count = len(headers)
    sizes = [max(max((width(x) for x in row[i].splitlines()), default=0) for row in data)
             for i in range(count)]
    available = max(count * 4, columns - 3 * count - 1)
    while sum(sizes) > available:
        index = sizes.index(max(sizes))
        sizes[index] -= 1
    def border(left, middle, right):
        return left + middle.join("─" * (s + 2) for s in sizes) + right
    lines = [border("┌", "┬", "┐")]
    for index, row in enumerate(data):
        chunks = [wrap(cell, size) for cell, size in zip(row, sizes)]
        for line_index in range(max(map(len, chunks))):
            cells = [chunk[line_index] if line_index < len(chunk) else "" for chunk in chunks]
            lines.append("│ " + " │ ".join(c + " " * (s - width(c)) for c, s in zip(cells, sizes)) + " │")
        if index == 0:
            lines.append(border("├", "┼", "┤"))
    lines.append(border("└", "┴", "┘"))
    return "\n".join(lines)


def parse_console_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--display", choices=("auto", "pretty", "plain", "legacy"),
                        default=os.environ.get("A5_BENCH_DISPLAY", "auto"))
    parser.add_argument("--verbose", action="store_true", default=os.environ.get("A5_BENCH_VERBOSE") == "1")
    parser.add_argument("--no-color", action="store_true", default="NO_COLOR" in os.environ)
    parser.add_argument("--log-file", default=os.environ.get("A5_BENCH_CONSOLE_LOG"))
    return parser.parse_known_args(argv)


class DiagnosticStderr:
    """Preserve direct stderr diagnostics (e.g. argparse), including in raw logs."""
    def __init__(self, session, original):
        self.session, self.original = session, original
        self.pending = ""

    def write(self, text):
        ui = self.session
        with ui.lock:
            ui.log.write(text)
            if ui.legacy:
                return self.original.write(text)
            self.pending += text
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if re.search(r"error|exception|traceback|failed", line, re.I):
                    ui.alert("ERROR", line)
                elif re.search(r"warning", line, re.I):
                    ui.alert("WARNING", line)
                else:
                    ui.emit(line)
        return len(text)

    def flush(self):
        with self.session.lock:
            if self.pending:
                self.session.emit(self.pending)
                self.pending = ""
            self.original.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)


class ConsoleSession:
    def __init__(self, options, *, stream=None, env=None, tick_seconds=1.0):
        self.options = options
        self.stream = stream if stream is not None else sys.stdout
        self.env = env or {}
        self.tick_seconds = tick_seconds
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.dynamic = self.tty and options.display in ("auto", "pretty") and os.environ.get("TERM") != "dumb"
        self.color = self.dynamic and not options.no_color and "NO_COLOR" not in os.environ
        self.legacy = options.display == "legacy"
        self.columns = max(40, min(110, shutil.get_terminal_size((96, 24)).columns))
        self.original_print = builtins.print
        self.original_stderr = sys.stderr
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.log = None
        self.log_path = Path(options.log_file).expanduser().resolve() if options.log_file else (
            Path.cwd() / "scripts" / "result" /
            f"console-{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}.log"
        )
        self.is_child = "A5_BENCH_CONSOLE_OWNER" in os.environ
        self.saved_env = {}
        self.total = self.done = 0
        self.phase_name = "读取配置 / 路由预检"
        self.phase_started = time.monotonic()
        self.active = True
        self.submitted = set()
        self.expected_requests = 0
        self.levels = []
        self.batch = None
        self.rank_mode = True
        self.rows = []
        self.warning_count = self.error_count = 0
        self.messages_seen = set()
        self.summary_paths = []
        self.last_plain_tick = 0.0
        self.sequence = 0
        self.sweep = None
        self.scene_shown = False
        self.process_heading = False

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("a", encoding="utf-8", buffering=1)
        for key, value in {
            "A5_BENCH_DISPLAY": self.options.display,
            "A5_BENCH_VERBOSE": "1" if self.options.verbose else "0",
            "A5_BENCH_CONSOLE_LOG": str(self.log_path),
            "A5_BENCH_CONSOLE_OWNER": os.environ.get("A5_BENCH_CONSOLE_OWNER", str(os.getpid())),
            **({"NO_COLOR": "1"} if self.options.no_color else {}),
        }.items():
            self.saved_env[key] = os.environ.get(key)
            os.environ[key] = value
        builtins.print = self.capture
        sys.stderr = DiagnosticStderr(self, self.original_stderr)
        if not self.legacy:
            if not self.is_child:
                self.emit("\nNative APC Benchmark · 可读回显\n诊断日志：" + str(self.log_path))
                self.emit("进度口径：已完成测试阶段；不是 token 百分比，也不是预计剩余时间。")
            self.thread = threading.Thread(target=self._heartbeat, name="benchmark-console", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
        with self.lock:
            if exc is not None:
                self.log.write("".join(traceback.format_exception(exc_type, exc, tb)))
                self.alert("ERROR", f"{exc_type.__name__}: {exc}")
            self.clear()
            builtins.print = self.original_print
            sys.stderr.flush()
            sys.stderr = self.original_stderr
            self.log.close()
            for key, value in self.saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return False

    def clear(self):
        if self.dynamic:
            self.stream.write("\r\x1b[2K")

    def emit(self, text):
        with self.lock:
            self.clear()
            self.stream.write(str(text) + "\n")
            self.stream.flush()

    def heading(self, text):
        if self.color:
            text = "\x1b[1;36m" + text + "\x1b[0m"
        self.emit("\n" + text)

    def alert(self, kind, message):
        key = (kind, clean(message))
        if key in self.messages_seen:
            return
        self.messages_seen.add(key)
        if kind == "ERROR":
            self.error_count += 1
        else:
            self.warning_count += 1
        title = "错误 / ERROR" if kind == "ERROR" else "警告 / WARNING"
        if self.color:
            title = ("\x1b[1;31m" if kind == "ERROR" else "\x1b[1;33m") + title + "\x1b[0m"
        self.emit("\n【" + title + "】")
        self.emit("\n".join(wrap(message, self.columns)))
        if "overlapping MTP" in message:
            self.emit("处理：共享全局指标仅选择一个 MTP 来源；保留完整的 D 路由端点列表。\n"
                      "当前已确认的双 D 部署可设置：\nA5_BENCH_PD_MTP_METRICS_URL=http://141.62.38.24:8090")
        if kind == "ERROR":
            self.emit("诊断日志：" + str(self.log_path))

    def progress_line(self):
        elapsed = time.monotonic() - self.phase_started
        if self.total:
            fraction = min(1, self.done / self.total)
            filled = int(12 * fraction)
            bar = "█" * filled + "░" * (12 - filled)
            progress = f"[{bar}] {self.done}/{self.total} {fraction:.0%}"
        else:
            progress = "[等待配置]"
        prefix = self.phase_name + (f" bs={self.batch}" if self.batch is not None else "")
        tail = f" · {elapsed:.0f}s"
        if self.expected_requests:
            tail += f" · 提交{len(self.submitted)}/{self.expected_requests} · 等待结果"
        return prefix + " " + progress + tail

    def _heartbeat(self):
        while not self.stop.wait(self.tick_seconds):
            with self.lock:
                if not self.active:
                    continue
                if self.dynamic:
                    self.clear()
                    # Keep one physical line on narrow terminals.
                    self.stream.write(wrap(self.progress_line(), self.columns - 1)[0])
                    self.stream.flush()
                elif time.monotonic() - self.last_plain_tick >= 10:
                    self.emit(self.progress_line())
                    self.last_plain_tick = time.monotonic()

    def phase(self, name, index, requests=0):
        if self.scene_shown and not self.process_heading:
            self.heading("三、测试过程")
            self.process_heading = True
        self.phase_name = name
        self.done = max(self.done, index)
        self.phase_started = time.monotonic()
        self.expected_requests = requests
        self.submitted.clear()
        self.active = True
        self.last_plain_tick = time.monotonic()
        self.emit(self.progress_line())

    def offset(self):
        index = self.levels.index(self.batch) if self.batch in self.levels else 0
        return 2 + index * (5 if self.rank_mode else 4)

    def scene(self, data, pd):
        self.scene_shown = True
        self.rank_mode = data.get("mode") != "load-balance"
        self.levels = [int(v) for v in re.findall(r"\d+", data.get("batch_sizes", data.get("levels", "")))]
        self.total = 2 + len(self.levels) * (5 if self.rank_mode else 4)
        lanes = data.get("logical_lanes", data.get("dp_size", "?"))
        mode = {"round-robin": "PD 分离 · 确定性轮询", "dp-rank": "PD 分离 · 旧 Rank 模式",
                "load-balance": "PD 分离 · 负载调度"}.get(data.get("mode"), "Native APC")
        self.heading("一、测试场景")
        self.emit(table(["项目", "配置"], [
            ["模式 / 模型", f"{mode} / {data.get('model', '?')}"],
            ["输入 / 输出 tokens", f"{data.get('prompt_tokens', '?')} / {data.get('output_tokens', '?')}"],
            ["输入来源", "合成 prompt（Native APC 当前路径）"],
            ["D Rank 数" if self.rank_mode else "客户端逻辑通道数", lanes],
            ["Batch 含义", "每个 D Rank 的请求数" if self.rank_mode else "每个客户端逻辑通道的请求数"],
            ["Batch 列表", ", ".join(map(str, self.levels))],
            ["每组总请求数", "; ".join(f"bs={b}: {b * int(lanes)}" for b in self.levels) if lanes.isdigit() else "见各组进度"],
            ["预热", "每组先预热，再正式测量" if self.rank_mode else "关闭"],
            ["推理入口", data.get("proxy", data.get("endpoint", "?"))],
        ], self.columns))
        self.heading("二、数据来源与统计口径")
        source_rows = [
            ["TPOT", "客户端 SSE 共同输出窗口，跳过每请求开头的预热 tokens"],
            ["TTFT", "提交到首个 Decode SSE 输出；PD 包含 P 排队、Prefill、KV 传输等" if pd else "客户端提交到首个 SSE 输出"],
            ["Decode TPS", "沿用原 Benchmark 的客户端 SSE / TPOT 推导口径"],
            ["APC", "Proxy 回传的 P 侧 cached_tokens" if pd else "服务端返回的 cached_tokens"],
            ["请求进度", "显示提交数量；本轮返回后才确认结果数，不表示 NPU 同步执行"],
        ]
        if pd:
            source_rows += [["P tokenize", self.env.get("A5_BENCH_PD_PREFILL_TOKENIZE_URL", "见 .env")],
                            ["D 路由端点", self.env.get("A5_BENCH_PD_DECODE_METRICS_URL", "见 .env")]]
        else:
            source_rows += [["MTP", data.get("endpoint", "?") + "/metrics 的前后计数增量"]]
        self.emit(table(["指标 / 用途", "来源与说明"], source_rows, self.columns))

    def result(self, data):
        self.active = False
        self.done = min(self.total, self.offset() + (5 if self.rank_mode else 4))
        self.expected_requests = 0
        self.emit(self.progress_line())
        self.heading(f"本组结果 · batch={data.get('batch')} · 请求={data.get('requests')}")
        self.emit(table(["延迟指标（ms）", "平均", "p50", "p95", "p99"], [
            ["TPOT", data.get("TPOT_avg_ms", "—"), data.get("TPOT_p50_ms", "—"),
             data.get("TPOT_p95_ms", "—"), data.get("TPOT_p99_ms", "—")],
            ["TTFT", "—", data.get("TTFT_p50_ms", "—"), "—", data.get("TTFT_p99_ms", "—")],
        ], self.columns))
        tps = data.get("DecodeTPS_G/C", data.get("DecodeTPS_G/LogicalLane", "—/—")).split("/")
        mtp = data.get("MTP_accept", data.get("MTP", "unavailable"))
        self.emit(table(["其他指标", "值"], [
            ["全局 Decode TPS（tokens/s）", tps[0]],
            ["每 D TPS" if self.rank_mode else "每逻辑通道 TPS", tps[-1]],
            ["TPOT p99 推导的每 D TPS" if self.rank_mode else "TPOT p99 推导的每通道 TPS", data.get("DecodeTPS_P99C", "—")],
            ["MTP 接受率", mtp],
            ["APC 校验 / 最小 cached tokens", f"{data.get('APC_status', '见 summary.json')} / {data.get('cached_tokens_min', '—')}"],
            ["MTP engine 数", data.get("MTP_engines", "见 summary.json")],
            ["共同窗口 / token 间隔样本", f"{data.get('window_ms', '—')} ms / {data.get('samples', '—')}"],
        ], self.columns))
        self.rows.append([data.get("batch", "?"), data.get("requests", "?"), data.get("TPOT_avg_ms", "—"),
                          data.get("TPOT_p99_ms", "—"), tps[0], mtp])

    def consume(self, message):
        """Translate known events; leave unknown output visible for diagnostics."""
        data = fields(message)
        if message.startswith(("PD_NATIVE_APC_SWEEP_BEGIN", "NATIVE_APC_SWEEP_BEGIN")):
            match = re.search(r"SWEEP_BEGIN (\d+)/(\d+)", message)
            self.sweep = tuple(map(int, match.groups())) if match else None
            self.active = False  # The child owns its progress display.
            self.heading(f"测试组合 {match.group(1)}/{match.group(2)}" if match else "测试组合")
            self.emit(f"输入 {data.get('input')} tokens · 输出 {data.get('output')} tokens")
            return True
        if message.startswith(("PD_NATIVE_APC_SWEEP_END", "NATIVE_APC_SWEEP_END")):
            if self.sweep:
                index, total = self.sweep
                self.emit(f"组合执行进度：{index}/{total}（{index/total:.0%}） · exit_code={data.get('exit_code')}")
            if data.get("exit_code") != "0":
                self.alert("ERROR", "该测试组合失败；查看上方错误块及诊断日志。")
            return True
        if message.startswith(("PD_NATIVE_APC_CONFIG", "NATIVE_APC_CONFIG")):
            self.scene(data, message.startswith("PD_"))
            return True
        if message.startswith("PD_MTP_SOURCES"):
            self.emit(table(["MTP 实际采集来源", "预期 engine 数"],
                            [[data.get("urls", "?"), data.get("expected_engines", "?")]], self.columns))
            return True
        if message.startswith("PD_MTP_UNAVAILABLE"):
            reason = re.sub(r"^(baseline|final) metrics unavailable: ", "", data.get("reason", message))
            self.alert("WARNING", "MTP 不可用；其他指标仍可完成。\n" + reason)
            return True
        if "LEVEL_FAILED" in message:
            self.active = False
            self.alert("ERROR", f"当前阶段：{self.phase_name}\nBatch：{data.get('batch', self.batch)}\n原因：{data.get('error', message)}")
            return True
        if message.startswith(("ERROR:", "Traceback")):
            self.active = False
            self.alert("ERROR", message)
            return True
        if message.startswith(("WARNING:", "PD_NATIVE_APC_WARNING")):
            # Keep the exact text in the log; display its existing measurement boundary once.
            self.emit("说明：客户端统计不证明 Worker/NPU 同步 Decode，精确 KV 传输耗时需服务端日志。")
            return True
        if message.startswith(("PD_NATIVE_APC_RESULT", "NATIVE_APC_RESULT")):
            self.result(data)
            return True
        if "SUMMARY_JSON " in message:
            path = message.split("SUMMARY_JSON ", 1)[1]
            self.summary_paths.append(path)
            self.heading("四、测试结果汇总")
            self.emit(table(["Batch", "请求", "TPOT均值 ms", "TPOT p99 ms", "全局TPS", "MTP接受率"], self.rows, self.columns))
            self.emit("详细结果：" + path)
            return True
        if "PARTIAL_JSON " in message:
            self.emit("已保存失败现场：" + message.split("PARTIAL_JSON ", 1)[1])
            return True
        if "ENV_RESTORED path=" in message or "ENV_KEPT path=" in message:
            self.emit(("配置已恢复：" if "RESTORED" in message else "保留本轮配置：") + data.get("path", ""))
            return True
        if message.startswith(("[PD_PROGRESS]", "[PROGRESS]")):
            event = message.split()[1]
            if "batch" in data:
                self.batch = int(data["batch"])
            base = self.offset()
            warm = 1 if self.rank_mode else 0
            count = int(data.get("requests", "0"))
            if event in ("WAIT_PROXY_BEGIN", "WAIT_MODEL_BEGIN"):
                self.phase("等待服务就绪", 0)
            elif event in ("WAIT_PROXY_DONE", "WAIT_MODEL_DONE", "PREPARE_PROMPT_BEGIN"):
                self.phase("准备并校验输入", 1)
            elif event in ("PROMPTS_READY", "PREPARE_PROMPT_DONE"):
                self.done = max(self.done, 2)
            elif event == "WARMUP_BEGIN":
                self.phase("预热", base, count)
            elif event == "WARMUP_DONE":
                self.emit(f"预热返回 · batch={self.batch} · 耗时 {data.get('elapsed', '?')}")
            elif event in ("MTP_BASELINE_BEGIN", "WARMUP_SKIPPED"):
                self.phase("采集 MTP 基线", base + warm)
            elif event in ("MTP_BASELINE", "MTP_BASELINE_DONE"):
                self.done = max(self.done, base + warm + 1)
                status = data.get("status", "?")
                self.emit(f"MTP 基线：{status}")
                if status != "ok" and message.startswith("[PROGRESS]"):
                    self.alert("WARNING", "MTP 基线采集不可用；本轮 MTP 将缺失。" + data.get("reason", ""))
            elif event == "MEASURE_BEGIN":
                self.phase("正式测量", base + warm + 1, count)
            elif event == "MEASURE_DONE":
                self.emit(f"正式测量返回 · 结果数 {data.get('completed', '?')} · 耗时 {data.get('elapsed', '?')}")
            elif event == "MTP_FINAL_BEGIN":
                self.phase("采集 MTP 结束值", base + warm + 2)
            elif event in ("APC_VALIDATE_BEGIN", "SUMMARY_BEGIN"):
                self.phase("校验与汇总", base + warm + 3)
            elif event == "LEVEL_DONE":
                self.active = False
                self.emit(f"本组完成 · batch={self.batch} · 总耗时 {data.get('elapsed', '?')}")
            return True
        if message.startswith("CAPACITY_REQUEST_SUBMIT"):
            identity = data.get("case", data.get("request_id"))
            if identity:
                self.submitted.add(identity)
            return True
        if message.startswith("PREFIX_WARMUP_DONE"):
            self.emit(f"预热请求：{data.get('ok', '?')} 成功 · cold={data.get('cold', '?')} · hit={data.get('hit', '?')}")
            return True
        if re.search(r"(?:^|[\s_=])(ERROR|FAILED|FAILURE|TIMEOUT|Traceback)(?=$|[\s_:])", message, re.I):
            self.alert("ERROR", message)
            return True
        if re.search(r"\b(WARNING|WARN)\b", message):
            self.alert("WARNING", message)
            return True
        return (message.startswith(("CAPACITY_", "PREFIX_WARMUP_", "PD_ROUND_ROBIN_PLAN", "== "))
                or message.startswith("metrics unavailable;"))

    def capture(self, *args, **kwargs):
        target = kwargs.get("file")
        if target is not None and target is not sys.stdout and target is not sys.stderr:
            return self.original_print(*args, **kwargs)
        sep, end = kwargs.get("sep", " "), kwargs.get("end", "\n")
        message = (" " if sep is None else sep).join(map(str, args))
        suffix = "\n" if end is None else end
        with self.lock:
            self.log.write(message + suffix)
            if self.legacy:
                return self.original_print(*args, **kwargs)
            try:
                handled = self.consume(message.strip())
            except Exception as exc:
                # Presentation must not discard a source diagnostic or abort inference.
                self.log.write(f"CONSOLE_RENDER_ERROR {type(exc).__name__}: {exc}\n")
                self.emit(message)
                return
            if not handled or self.options.verbose:
                if message.strip():
                    self.emit(message)

    def finish(self, code):
        with self.lock:
            self.active = False
            if self.legacy:
                return code
            if code:
                if not self.error_count:
                    self.alert("ERROR", f"测试未成功结束，退出码={code}")
                self.emit(f"测试失败 · exit_code={code}")
            elif self.sweep:
                self.emit("全部测试组合执行完成；各组指标缺失与警告见上方结果。")
            else:
                self.emit("测试完成" + (f" · 存在 {self.warning_count} 条警告，请核对缺失指标" if self.warning_count else ""))
            self.emit("完整诊断日志：" + str(self.log_path))
        return code
