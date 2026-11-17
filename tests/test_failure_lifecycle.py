import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
import httpx
from dsa_bench.workflows import plain_case
from dsa_bench.trace import summarize_trace
from pd_barrier.client import RankBridge
from pd_barrier.protocol import Coordinator
from pd_barrier.server import Server
from barrier_fakes import CAPACITY
from test_unified import config


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_preserves_failed_inflight_rows(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t, "kvaf-lb")
            sink = {}
            started = asyncio.Event()
            closed = []

            async def backend(req):
                started.set()
                try:
                    await asyncio.sleep(30)
                finally:
                    closed.append(True)
                return httpx.Response(200)

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(backend)
            ) as http:
                task = asyncio.create_task(
                    plain_case(
                        c,
                        [[1] * 128, [2] * 128],
                        8,
                        2,
                        "cancel",
                        lambda _: None,
                        http,
                        sink,
                    )
                )
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(closed)
            self.assertTrue(sink["requests"])
            self.assertEqual(sink["client"]["successful"], 0)
            self.assertTrue(all(r["status"] == "FAILED" for r in sink["requests"]))

    async def test_idle_bridge_reregisters_after_coordinator_restart(self):
        token = "test-coordinator-token-24-characters"
        server = Server(("127.0.0.1", 0), Coordinator(1), token)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        bridge = RankBridge(
            {
                "rank": 0,
                "url": f"http://127.0.0.1:{server.server_port}",
                "token": token,
            },
            CAPACITY,
        )
        try:
            for _ in range(100):
                if server.coordinator.nodes:
                    break
                await asyncio.sleep(0.01)
            self.assertIn(0, server.coordinator.nodes)
            with server.lock:
                server.coordinator = Coordinator(1)
            for _ in range(100):
                if server.coordinator.nodes:
                    break
                await asyncio.sleep(0.01)
            self.assertIn(0, server.coordinator.nodes)
            self.assertIsNone(bridge.error)
        finally:
            bridge.close()
            await asyncio.to_thread(server.shutdown)
            server.server_close()
            thread.join()


class TraceTests(unittest.TestCase):
    def test_case_filter_duplicate_files_and_partial_coverage(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "P-0-1.jsonl"
            p.write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {
                            "event": "P_CONTROL_RPC",
                            "request_ids": ["cmpl-case-A-0"],
                            "rank": 0,
                            "start_ns": 1,
                            "end_ns": 1000001,
                        },
                        {
                            "event": "P_CONTROL_RPC",
                            "request_ids": ["different"],
                            "rank": 0,
                            "start_ns": 0,
                            "end_ns": 999999999,
                        },
                        {"event": "TRACE_END", "dropped": 4},
                    ]
                )
            )
            (Path(t) / "copy.jsonl").write_bytes(p.read_bytes())
            r = summarize_trace([t], case_id="case-A")
            self.assertEqual(r["files"], 1)
            self.assertEqual(r["spans_ms"]["P_CONTROL_RPC"]["mean"], 1)
            self.assertEqual(r["status"], "PARTIAL")
            self.assertEqual(r["dropped_events_reported"], 4)
