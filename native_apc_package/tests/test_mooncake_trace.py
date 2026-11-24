"""CPU tests; no torch/vLLM required. CI also tests against the pinned upstream file."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import sys
import threading
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kv_trace import report, runtime

spec = importlib.util.spec_from_file_location("installer", ROOT / "scripts/install_mooncake_trace.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def event(name, ms, **fields):
    return dict(schema=1, event=name, ns=int(ms * 1e6), stream_id="worker1",
                run_id="r", request_id="d1", **fields)


def fixture():
    es = [event("receive_begin", 0, remote_request_id="p1", remote_engine_id="p"),
          event("dispatch_end", 2)]
    for tid in ("a", "b"):
        es += [
            event("enqueue", 1, task_id=tid),
            event("task_begin", 3, task_id=tid),
            event("metadata_cache", 3, task_id=tid, hit=True),
            event("prepare_begin", 3, task_id=tid),
            event("prepare_end", 4, task_id=tid),
            event("read_begin", 4, task_id=tid, bytes=1024),
            event("read_end", 14, task_id=tid, ok=True),
            event("pull_done", 14, task_id=tid, failed=False),
            event("notify_begin", 15, task_id=tid, notify_id=tid),
            event("notify_result", 17, task_id=tid, notify_id=tid, ok=True),
            event("notify_end", 17, task_id=tid, notify_id=tid),
            event("task_end", 17, task_id=tid)]
    es += [event("postprocess_begin", 14, task_id="b"),
           event("postprocess_end", 15, task_id="b", ok=True),
           event("ready", 15, failed=False), event("reported", 16)]
    return es


class ReportTests(unittest.TestCase):
    def test_parallel_sums_are_not_total(self):
        rows, tasks, summary = report.summarize(fixture())
        r = rows[0]
        self.assertEqual(r["status"], "OK")
        self.assertEqual(r["kv_receive_total_ms"], 15)
        self.assertEqual(r["kv_read_sum_ms"], 20)
        self.assertEqual(r["queue_wait_sum_ms"], 4)
        self.assertEqual(r["completion_notify_sum_ms"], 4)
        self.assertEqual(r["completion_poll_wait_ms"], 1)
        self.assertEqual(r["bytes"], 2048)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(summary["metrics"]["kv_receive_total_ms"]["count"], 1)

    def test_failure_is_not_success(self):
        es = fixture()
        next(e for e in es if e["event"] == "read_end")["ok"] = False
        rows, _, summary = report.summarize(es)
        self.assertEqual(rows[0]["status"], "FAILED")
        self.assertEqual(summary["metrics"]["kv_read_sum_ms"]["count"], 0)

    def test_missing_end_is_not_zero(self):
        es = [e for e in fixture() if not (e["event"] == "read_end" and e.get("task_id") == "a")]
        rows, _, _ = report.summarize(es)
        self.assertEqual(rows[0]["status"], "INCOMPLETE")

    def test_notify_failure_after_ready(self):
        es = [e for e in fixture() if not (e["event"] == "notify_result" and e.get("task_id") == "a")]
        rows, _, _ = report.summarize(es)
        self.assertEqual(rows[0]["notification_failures"], 1)
        self.assertEqual(rows[0]["kv_receive_total_ms"], 15)
        self.assertEqual(rows[0]["status"], "INCOMPLETE")

    def test_zero_transfer_excluded(self):
        es = [event("receive_begin", 0), event("virtual", 1),
              event("ready", 1, failed=False), event("reported", 2)]
        rows, _, summary = report.summarize(es)
        self.assertEqual(rows[0]["status"], "ZERO_TRANSFER")
        self.assertEqual(summary["metrics"]["kv_receive_total_ms"]["count"], 0)

    def test_cold_metadata_and_mapping(self):
        es = fixture()
        next(e for e in es if e["event"] == "metadata_cache")["hit"] = False
        es += [event("metadata_fetch_begin", 3, task_id="a"),
               event("metadata_fetch_end", 3.5, task_id="a", ok=True),
               dict(event("proxy_route", 999), remote_engine_id="p", remote_request_id="p1",
                    request_id="client1", attempt_id="attempt1", stream_id="proxy")]
        rows, _, summary = report.summarize(es)
        self.assertEqual(rows[0]["metadata_fetch_sum_ms"], .5)
        self.assertEqual(rows[0]["proxy_request_ids"], "client1")
        self.assertEqual(summary["cold_metadata_requests"]["count"], 1)

    def test_different_workers_and_runs_never_merge(self):
        a = fixture()
        b = [dict(e, stream_id="worker2", ns=e["ns"] + 90000000000) for e in a]
        c = [dict(e, run_id="other") for e in a]
        rows, _, _ = report.summarize(a + b + c)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["kv_receive_total_ms"] == 15 for r in rows))

    def test_deduplicate_collections_and_detect_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            es = [dict(e, seq=i + 1) for i, e in enumerate(fixture())]
            data = "".join(json.dumps(e) + "\n" for e in es)
            Path(d, "a.jsonl").write_text(data)
            Path(d, "b.jsonl").write_text(data + "{")
            events, warnings = report.load_events([d])
            self.assertEqual(len(events), len(es))
            self.assertTrue(any("stream_end" in w for w in warnings))
            self.assertTrue(any("b.jsonl" in w for w in warnings))

    def test_missing_entire_notification_is_detected(self):
        es = [e for e in fixture() if not e["event"].startswith("notify_")]
        rows, _, _ = report.summarize(es)
        self.assertEqual(rows[0]["status"], "INCOMPLETE")

    def test_cli_writes_report_and_strict_rejects_partial(self):
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d, "events.jsonl")
            es = [dict(e, seq=i + 1) for i, e in enumerate(fixture())]
            trace.write_text("".join(json.dumps(e) + "\n" for e in es))
            with patch.object(sys, "argv", ["report", str(trace), "--out", d + "/out", "--strict"]), \
                 patch("builtins.print"):
                self.assertEqual(report.main(), 2)
            self.assertTrue(Path(d, "out/requests.csv").exists())
            self.assertTrue(Path(d, "out/tasks.csv").exists())
            self.assertTrue(Path(d, "out/report.html").exists())
            summary = json.loads(Path(d, "out/summary.json").read_text())
            self.assertEqual(summary["counts"]["OK"], 1)

    def test_reused_request_id_is_incomplete(self):
        rows, _, _ = report.summarize(fixture() + [event("receive_begin", 22)])
        self.assertEqual(rows[0]["status"], "INCOMPLETE")


class RuntimeTests(unittest.TestCase):
    def test_disabled_preserves_transfer(self):
        engine = Mock()
        engine.batch_transfer_sync_read.return_value = -1
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime.read(engine, "peer", [1], [2], [3], {}), -1)
        engine.batch_transfer_sync_read.assert_called_once_with("peer", [1], [2], [3])

    def test_enabled_preserves_exception(self):
        engine = Mock()
        engine.batch_transfer_sync_read.side_effect = RuntimeError("transfer failed")
        with patch.object(runtime, "enabled", return_value=True), patch.object(runtime, "emit") as emit:
            with self.assertRaisesRegex(RuntimeError, "transfer failed"):
                runtime.read(engine, "peer", [], [], [], {})
            self.assertFalse(emit.call_args.kwargs["ok"])

    def test_concurrent_json_records(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.dict(os.environ, {"MOONCAKE_BENCH_TRACE_DIR": d}):
                threads = [threading.Thread(target=lambda: [runtime.emit("test") for _ in range(20)])
                           for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                runtime.close()
            es = [json.loads(x) for x in next(Path(d).glob("*.jsonl")).read_text().splitlines()]
            self.assertEqual(sum(e["event"] == "test" for e in es), 80)
            self.assertEqual([e["seq"] for e in es], list(range(1, len(es) + 1)))

    def test_trace_write_error_does_not_escape(self):
        with patch.dict(os.environ, {"MOONCAKE_BENCH_TRACE_DIR": "/unused"}), \
             patch.object(runtime, "_pid", None), \
             patch.object(Path, "mkdir", side_effect=OSError("disk error")), \
             patch.object(runtime, "_warn") as warn:
            runtime.emit("event")
            warn.assert_called_once()


class InstallerTests(unittest.TestCase):
    def test_unknown_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            installer.patched_source(b"pass\n")

    @unittest.skipUnless(os.environ.get("MOONCAKE_TRACE_UPSTREAM_FILE"), "set pinned upstream file for integration")
    def test_install_compile_idempotence_restore_and_real_handler(self):
        original = Path(os.environ["MOONCAKE_TRACE_UPSTREAM_FILE"]).read_bytes()
        patched = installer.patched_source(original)
        compile(patched, "<patched-mooncake>", "exec")
        tree = ast.parse(patched)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVCacheRecvingThread")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_handle_request")
        scope = dict(Any=object, _trace=runtime, logger=Mock())
        exec(compile(ast.Module(body=[method], type_ignores=[]), "<real-handler>", "exec"), scope)
        fake = Mock()
        fake._is_failed_recv_request.return_value = False
        fake._mark_request_task_done.return_value = True
        fake.pending_reformat_lock = threading.Lock()
        fake.proc_not_transfer_request_lock = threading.Lock()
        meta = dict(request_id="d", remote_request_id="p", remote_host="host",
                    remote_handshake_port=1, remote_port_send_num={}, all_task_done=True,
                    local_block_ids=([1],))
        with patch.object(runtime, "emit") as emit:
            scope["_handle_request"](fake, meta)
            ready = [c for c in emit.call_args_list if c.args[0] == "ready"]
            self.assertEqual(len(ready), 1)
            self.assertFalse(ready[0].kwargs["failed"])
        fake._transfer_kv_cache_all_groups.side_effect = RuntimeError("failed")
        with patch.object(runtime, "emit") as emit:
            scope["_handle_request"](fake, meta)
            ready = [c for c in emit.call_args_list if c.args[0] == "ready"]
            self.assertTrue(ready[0].kwargs["failed"])
        # Execute the actual patched handler + ACK method with fake transport,
        # write real JSONL, then consume it through the offline report.
        notify_method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                             and n.name == "_send_done_recv_signal")
        scope.update(zmq=SimpleNamespace(Socket=object), logging=SimpleNamespace(DEBUG=10),
                     RemotePortInfo=dict, DONE_RECVING_MSG=b"done_recving_msg",
                     ensure_zmq_send=lambda *a: None,
                     ensure_zmq_recv=lambda *a: b"ACK")
        exec(compile(ast.Module(body=[notify_method], type_ignores=[]),
                     "<real-notify>", "exec"), scope)
        fake._send_done_recv_signal = lambda *a: scope["_send_done_recv_signal"](fake, *a)
        engine = Mock()
        engine.batch_transfer_sync_read.return_value = 0
        def transfer(meta):
            runtime.emit("metadata_cache", meta, hit=True)
            with runtime.span("prepare", meta):
                pass
            runtime.read(engine, "peer", [1], [2], [1024], meta)
        fake._transfer_kv_cache_all_groups = transfer
        with tempfile.TemporaryDirectory() as logs:
            with patch.dict(os.environ, {"MOONCAKE_BENCH_TRACE_DIR": logs,
                                        "MOONCAKE_BENCH_TRACE_RUN_ID": "integration"}):
                runtime.emit("receive_begin", meta)
                runtime.enqueue(meta)
                runtime.emit("dispatch_end", meta)
                scope["_handle_request"](fake, meta)
                runtime.emit("reported", request_id="d")
                runtime.close()
            events, warnings = report.load_events([logs])
            rows, _, _ = report.summarize(events)
            self.assertFalse(warnings)
            self.assertEqual(rows[0]["status"], "OK", rows)
            self.assertEqual(rows[0]["bytes"], 1024)
            self.assertEqual(rows[0]["notification_failures"], 0)
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / installer.SPEC["path"]
            target.parent.mkdir(parents=True)
            target.write_bytes(original)
            self.assertEqual(installer.install(d, check=True), "CHECK_OK")
            installer.install(d)
            self.assertEqual(target.read_bytes(), patched)
            installer.install(d)
            target.write_bytes(patched + b"\n# local edit")
            with self.assertRaisesRegex(ValueError, "changed"):
                installer.install(d, restore=True)
            target.write_bytes(patched)
            installer.install(d, restore=True)
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
