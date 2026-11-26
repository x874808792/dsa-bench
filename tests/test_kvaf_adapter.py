import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import httpx
from pd_barrier.kvaf_proxy import create_app
from pd_barrier.kvaf_support import check_capacity, refresh
from pd_barrier.kvaf_observer import attach_receiver
from pd_barrier.protocol import BarrierError, capacity_required, make_manifest
from barrier_fakes import CAPACITY


class CapacityTests(unittest.TestCase):
    def test_ddr_and_receivers_are_both_checked(self):
        m = make_manifest("a", 2, 2, 8192, 1024)
        c = dict(
            CAPACITY,
            kvaf_rank=0,
            target_layers=78,
            ddr_free_slots=100000,
            receive_free_slots=2,
        )
        self.assertGreater(check_capacity(m, c), 0)
        capacity_required(m, c)
        for fields in (dict(ddr_free_slots=1), dict(receive_free_slots=1)):
            with self.assertRaisesRegex(BarrierError, "CAPACITY_INSUFFICIENT"):
                capacity_required(m, dict(c, **fields))

    def test_worker_snapshot_off_mode_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(
                json.dumps(dict(run_id="test", capacity_dir=tmp, kv_trace="off"))
            )
            r = NS(
                runtime=NS(lock=threading.RLock()),
                writer=NS(
                    slots={(656, 128): NS(free=[1], capacity=100, next_key=10)},
                    receiving=set(),
                    requests={},
                ),
                pool=NS(indices={"a": 0}, policy=NS(_receive_free=[0, 1])),
                requests={},
            )
            r.seed = lambda *a: None
            r.release = lambda *a: None
            with patch.dict(os.environ, {"A5_BENCH_KVAF_CONFIG": str(cfg)}):
                attach_receiver(r, 0)
                cap = refresh({"kvaf_rank": 0})
                self.assertEqual(cap["ddr_free_slots"], 91)
                r.requests["active"] = 1
                r.seed()
                with self.assertRaisesRegex(BarrierError, "NOT_DRAINED"):
                    refresh(cap)
                r.requests.clear()
                r.release()
                refresh(cap)
                slots = NS(extents=[(3, 7), (12, 18)])
                r.writer.slots[656, 128] = slots
                r.release()
                self.assertEqual(refresh(cap)["ddr_free_slots"], 10)
                slots.extents.clear()
                r.seed()
                self.assertEqual(refresh(cap)["ddr_free_slots"], 0)
                self.assertFalse(list(Path(tmp).glob("*.jsonl")))

    def test_stale_run_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg"
            cfg.write_text(json.dumps(dict(run_id="new", capacity_dir=tmp)))
            (Path(tmp) / "rank-0.json").write_text(
                json.dumps(dict(run_id="old", pid=os.getpid()))
            )
            with patch.dict(os.environ, {"A5_BENCH_KVAF_CONFIG": str(cfg)}):
                with self.assertRaises(BarrierError):
                    refresh({"kvaf_rank": 0})


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_d_first_generation_and_exact_prefill(self):
        seen = []
        app = None

        async def backend(req):
            if req.url.path == "/health":
                return httpx.Response(200)
            body = json.loads(req.content)
            seen.append((req.url.host, body))
            if req.url.host == "d1":
                self.assertEqual(
                    body["kv_transfer_params"]["benchmark_barrier"]["request_id"],
                    "e-D1-R0",
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://proxy"
                ) as cb:
                    meta = dict(
                        request_id="cmpl-e-D1-R0-0",
                        kvaf_generation="abc",
                        do_remote_decode=True,
                        remote_host="d1",
                        remote_port=31001,
                    )
                    a, b = await asyncio.gather(
                        cb.post("/v1/metaserver", json=meta),
                        cb.post("/v1/metaserver", json=meta),
                    )
                    self.assertEqual(a.status_code, 200)
                    self.assertEqual(b.status_code, 200)
                return httpx.Response(200, content=b"data: [DONE]\n\n")
            self.assertEqual(req.url.host, "p1")
            self.assertEqual(body["max_tokens"], 1)
            self.assertEqual(body["kv_transfer_params"]["kvaf_generation"], "abc")
            return httpx.Response(200, json={})

        app = create_app(
            dict(prefill=["http://p0", "http://p1"], decode=["http://d0", "http://d1"]),
            "http://proxy",
            transport=httpx.MockTransport(backend),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as c:
                headers = {
                    "X-PD-Prefill-Rank": "1",
                    "X-PD-Decode-Rank": "1",
                    "X-Request-Id": "e-D1-R0",
                }
                payload = dict(
                    prompt=[1, 2],
                    stream=True,
                    max_tokens=128,
                    kv_transfer_params=dict(
                        benchmark_barrier=dict(epoch_id="e", request_id="e-D1-R0")
                    ),
                )
                response = await c.post(
                    "/v1/completions", json=payload, headers=headers
                )
                self.assertEqual(response.text, "data: [DONE]\n\n")
                self.assertEqual(response.headers["X-PD-Decode-Rank"], "1")
                self.assertEqual([v[0] for v in seen], ["d1", "p1"])
                headers["X-PD-Prefill-Rank"] = "0"
                self.assertEqual(
                    (
                        await c.post("/v1/completions", json=payload, headers=headers)
                    ).status_code,
                    400,
                )
                self.assertEqual(
                    (
                        await c.post("/v1/metaserver", json={"request_id": "missing"})
                    ).status_code,
                    404,
                )


class TraceTests(unittest.TestCase):
    def test_sdk_profile_preserves_native_completion_contract(self):
        class CpuTransfer:
            def publish(self):
                return "published"

        class MemorySink:
            instances = []

            def __init__(self, *a):
                self.rows = []
                self.dropped = 0
                self.instances.append(self)

            def emit(self, row):
                self.rows.append(row)

            def flush(self):
                pass

        module = "vllm_ascend.distributed.kv_transfer.kvaf.pd.transfer"
        for mode in ("pd-npu-receive",):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "cfg"
                cfg.write_text(
                    json.dumps(
                        dict(
                            run_id="test",
                            capacity_dir=tmp,
                            trace_dir=tmp,
                            kv_trace=mode,
                        )
                    )
                )
                calls = []

                def native(*a, **kw):
                    calls.append(kw)
                    return dict(
                        state="DONE", sequence=17, profile={"kernel_event_us": 12}
                    )

                rt = NS(lock=threading.RLock(), batch_get_raw_addr=native)
                for name in (
                    "prepare_put",
                    "submit_cpu_pull",
                    "wait_cpu_pull",
                    "commit_put",
                    "wait_compute",
                ):
                    setattr(rt, name, lambda *a, **kw: None)
                r = NS(
                    runtime=rt,
                    writer=NS(
                        slots={(656, 128): NS(free=[], capacity=100, next_key=0)},
                        receiving=set(),
                        requests={},
                    ),
                    pool=NS(indices={"a": 0}, policy=NS(_receive_free=[0])),
                    requests={},
                )
                for name in (
                    "seed",
                    "release",
                    "_pull",
                    "_plan",
                    "_maybe_publish",
                    "_cpu_pull",
                ):
                    setattr(r, name, lambda *a, **kw: None)
                with (
                    patch.dict(os.environ, {"A5_BENCH_KVAF_CONFIG": str(cfg)}),
                    patch.dict(sys.modules, {module: NS(CpuPullTransfer=CpuTransfer)}),
                    patch("pd_barrier.kvaf_observer.Sink", MemorySink),
                ):
                    attach_receiver(r, 0)
                    self.assertEqual(
                        rt.batch_get_raw_addr(), dict(state="DONE", sequence=17)
                    )
                    self.assertEqual(calls, [{"profile": True}])
                    self.assertEqual(
                        MemorySink.instances[-1].rows[-1]["profile"]["kernel_event_us"],
                        12,
                    )

    def test_no_connector_keeps_native_configuration(self):
        from pd_barrier.integration import configure

        configure(NS(kv_transfer_config=None))

    def test_non_transfer_calls_are_not_in_transfer_trace(self):
        from pd_barrier.kvaf_observer import wrap, _local

        rows = []
        obj = NS(call=lambda: 42)
        sink = NS(emit=rows.append)
        wrap(obj, "call", sink, "STAGE")
        _local.context = {}
        self.assertEqual(obj.call(), 42)
        self.assertEqual(rows, [])
        try:
            _local.context = {"request_id": "r"}
            self.assertEqual(obj.call(), 42)
            self.assertEqual(rows[0]["request_id"], "r")
        finally:
            _local.context = {}

    def test_overlap_not_summed_and_bytes_deduplicated(self):
        from dsa_bench.trace import summarize_trace

        module = NS(summarize=summarize_trace)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.jsonl"
            byte = dict(
                event="PULL_BYTES",
                request_id="r",
                generation="g",
                layer="l",
                path="cpu",
                bytes=128,
            )
            p.write_text(
                "\n".join(
                    map(
                        json.dumps,
                        [
                            byte,
                            byte,
                            dict(event="CPU_PULL_TOTAL", start_ns=0, end_ns=1000000),
                            dict(event="TRACE_CHECKPOINT", dropped=2),
                            dict(event="TRACE_END", dropped=3),
                        ],
                    )
                )
            )
            result = module.summarize([p])
            self.assertEqual(result["bytes"]["cpu"], 128)
            self.assertEqual(result["spans_ms"]["CPU_PULL_TOTAL"]["mean"], 1)
            self.assertEqual(result["dropped_events_reported"], 3)
