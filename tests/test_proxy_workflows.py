"""CPU fake backends exercise HTTP/SSE/control contracts, not NPU performance."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import httpx
from dsa_bench.proxy import create_app
from pd_barrier.protocol import Coordinator
from pd_barrier.runner import run_case
from barrier_fakes import CAPACITY
from test_unified import sse


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_lb_kvaf_independent_selection_generation_and_cleanup(self):
        app = None
        seen = []

        async def backend(req):
            if req.url.path == "/health":
                return httpx.Response(200)
            body = json.loads(req.content)
            seen.append((req.url.host, body))
            if req.url.host.startswith("d"):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://proxy"
                ) as cb:
                    response = await cb.post(
                        "/v1/metaserver",
                        json={
                            "request_id": "cmpl-" + body["request_id"] + "-0",
                            "kvaf_generation": "g-" + body["request_id"],
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                await asyncio.sleep(0.01)
                return httpx.Response(200, content=sse(body).encode())
            self.assertNotIn("benchmark_barrier", body["kv_transfer_params"])
            self.assertIn("kvaf_generation", body["kv_transfer_params"])
            return httpx.Response(200, json={})

        app = create_app(
            {
                "prefill": ["http://p0", "http://p1"],
                "decode": ["http://d0", "http://d1"],
            },
            "http://proxy",
            transport=httpx.MockTransport(backend),
            mode="lb",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as c,
        ):
            busy = app.state.p_pool.acquire(0)
            responses = await asyncio.gather(
                *(
                    c.post(
                        "/v1/completions",
                        json={
                            "model": "glm",
                            "prompt": [i] * 128,
                            "max_tokens": 8,
                            "stream": True,
                            "request_id": f"r{i}",
                        },
                    )
                    for i in range(4)
                )
            )
            self.assertEqual(
                {r.headers["X-PD-Decode-Rank"] for r in responses}, {"0", "1"}
            )
            self.assertTrue(
                any(
                    r.headers["X-PD-Prefill-Rank"] != r.headers["X-PD-Decode-Rank"]
                    for r in responses
                )
            )
            app.state.p_pool.release(busy)
            for r in responses:
                self.assertIn("[DONE]", r.text)
        self.assertEqual(app.state.pending, {})
        self.assertEqual(app.state.d_pool.active, [0, 0])
        self.assertEqual(app.state.p_pool.active, [0, 0])

    async def test_mooncake_metadata_forwarding_and_failure_no_replay(self):
        for fail in (False, True):
            seen = []

            async def backend(req):
                body = json.loads(req.content)
                seen.append(req.url.host)
                if req.url.host == "p":
                    self.assertTrue(body["kv_transfer_params"]["do_remote_decode"])
                    self.assertNotIn("benchmark_barrier", body["kv_transfer_params"])
                    return httpx.Response(
                        503 if fail else 200,
                        json={
                            "kv_transfer_params": {
                                "do_remote_prefill": True,
                                "remote_engine_id": "p",
                            }
                        },
                    )
                self.assertEqual(body["kv_transfer_params"]["remote_engine_id"], "p")
                return httpx.Response(200, content=sse(body).encode())

            app = create_app(
                {"prefill": ["http://p"], "decode": ["http://d"]},
                "http://proxy",
                transport=httpx.MockTransport(backend),
                connector="mooncake",
                mode="lb",
            )
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://proxy"
                ) as c,
            ):
                response = await c.post(
                    "/v1/completions",
                    json={"prompt": [1] * 128, "max_tokens": 8, "stream": True},
                )
            self.assertEqual(seen, ["p"] if fail else ["p", "d"])
            self.assertEqual(app.state.p_pool.active, [0])
            self.assertIn("error" if fail else "[DONE]", response.text)

    async def test_kvaf_prefill_failure_interrupts_silent_decode(self):
        app = None
        callback = None

        async def backend(req):
            nonlocal callback
            if req.url.host == "p":
                return httpx.Response(503, json={"error": "failed"})

            async def cb():
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://proxy"
                ) as c:
                    return await c.post(
                        "/v1/metaserver",
                        json={"request_id": "cmpl-r-0", "kvaf_generation": "g"},
                    )

            callback = asyncio.create_task(cb())
            await asyncio.sleep(10)
            return httpx.Response(200)

        app = create_app(
            {"prefill": ["http://p"], "decode": ["http://d"]},
            "http://proxy",
            timeout=2,
            transport=httpx.MockTransport(backend),
            mode="lb",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as c,
        ):
            began = time.monotonic()
            r = await c.post(
                "/v1/completions",
                json={
                    "prompt": [1],
                    "max_tokens": 8,
                    "stream": True,
                    "request_id": "r",
                },
            )
            self.assertLess(time.monotonic() - began, 1)
            self.assertIn("error", r.text)
            if callback:
                await callback
        self.assertEqual(app.state.pending, {})
        self.assertEqual(app.state.d_pool.active, [0])

    async def test_invalid_pinned_lb_and_generation(self):
        app = create_app(
            {"prefill": ["http://p"], "decode": ["http://d"]}, "http://proxy", mode="lb"
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as c,
        ):
            r = await c.post(
                "/v1/completions",
                json={"prompt": [1], "stream": True},
                headers={"X-PD-Decode-Rank": "0"},
            )
            self.assertEqual(r.status_code, 400)
            self.assertEqual(app.state.d_pool.active, [0])


class BarrierRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def run_fake(self, connector, capacity_reject=False):
        co = Coordinator(2)
        for rank in range(2):
            cap = dict(CAPACITY)
            if connector == "kvaf":
                cap.update(
                    kvaf_rank=rank,
                    target_layers=4,
                    ddr_free_slots=100000,
                    receive_free_slots=16,
                )
            if capacity_reject:
                cap["max_num_seqs"] = 0
            co.hello(rank, f"worker-{rank}", cap)

        def ev(rank, event, **fields):
            co.on_event(
                rank,
                dict(
                    event=event,
                    epoch_id=co.epoch["manifest"]["epoch_id"],
                    clock_domain="same",
                    timestamp_monotonic_ns=100,
                    **fields,
                ),
            )

        app = None

        async def backend(req):
            if req.url.path == "/health":
                return httpx.Response(200)
            b = json.loads(req.content)
            rank = int(req.url.host[-1])
            if req.url.host.startswith("p"):
                return httpx.Response(
                    200, json={"kv_transfer_params": {"do_remote_prefill": True}}
                )
            rid = b["request_id"]
            if connector == "kvaf":
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://proxy"
                ) as cb:
                    r = await cb.post(
                        "/v1/metaserver",
                        json={
                            "request_id": "cmpl-" + rid + "-0",
                            "kvaf_generation": "gen",
                        },
                    )
                    assert r.status_code == 200
            ev(rank, "KV_READY", request_id=rid)
            while co.epoch["status"] != "RELEASED":
                await asyncio.sleep(0.001)
            ev(rank, "FIRST_SCHEDULED", request_id=rid, batch_size=1)
            for seq in range(1, b["max_tokens"] + 1):
                co.on_event(
                    rank,
                    dict(
                        event="DECODE_STEP",
                        epoch_id=co.epoch["manifest"]["epoch_id"],
                        clock_domain="same",
                        host_clock_domain="boot",
                        timestamp_monotonic_ns=seq * 1000000,
                        step_seq=seq,
                        batch_size=1,
                        counts={rid: seq},
                        deltas={rid: 1},
                        mtp_stats={rid: {"draft": 3, "accepted": 1}},
                    ),
                )
            ev(rank, "FINISHED", request_id=rid)
            return httpx.Response(200, content=sse(b).encode())

        app = create_app(
            {
                "prefill": ["http://p0", "http://p1"],
                "decode": ["http://d0", "http://d1"],
            },
            "http://proxy",
            transport=httpx.MockTransport(backend),
            connector=connector,
        )
        asgi = httpx.ASGITransport(app=app)

        async def control(req):
            if req.url.host == "proxy":
                return await asgi.handle_async_request(req)
            try:
                data = json.loads(req.content) if req.content else {}
                if req.url.path == "/epochs":
                    co.create(data)
                    for rank in range(2):
                        ev(rank, "RESERVED")
                    for rank in range(2):
                        ev(rank, "ARMED")
                elif req.url.path == "/release":
                    co.release(data["epoch_id"])
                elif req.url.path == "/abort":
                    co.abort(data["reason"])
                if co.epoch and co.epoch["status"] in ("COMPLETE", "ABORTED"):
                    for rank in range(2):
                        if (
                            co.nodes[rank].drained_epoch
                            != co.epoch["manifest"]["epoch_id"]
                        ):
                            ev(rank, "DRAINED")
                return httpx.Response(
                    200,
                    json={"events": co.events}
                    if req.url.path == "/events"
                    else co.snapshot(),
                )
            except ValueError as exc:
                return httpx.Response(409, json={"error": str(exc)})

        cls = httpx.AsyncClient
        async with app.router.lifespan_context(app):
            with tempfile.TemporaryDirectory() as t:
                root = Path(t)
                (root / "token").write_text("test-token-with-more-than-24-chars")
                (root / "prompts").write_text(
                    "\n".join(
                        json.dumps({"prompt_token_ids": [i] * 128}) for i in (1, 2)
                    )
                )
                args = NS(
                    dp_size=2,
                    prompts_jsonl=root / "prompts",
                    tokenizer=None,
                    timeout=2,
                    results=root / "results",
                    token_file=root / "token",
                    api_key="",
                    proxy="http://proxy",
                    coordinator="http://control",
                    model="glm",
                    window_trim=0.1,
                    return_errors=True,
                    emit=lambda *a, **kw: None,
                    quiet_report=True,
                    skip_capacity_insufficient=True,
                )

                def client(**kwargs):
                    return cls(transport=httpx.MockTransport(control), **kwargs)

                # Only the runner's client factory is replaced; backend callbacks use saved cls.
                with patch("pd_barrier.runner.httpx.AsyncClient", side_effect=client):
                    # callback uses httpx.AsyncClient too, so route all constructor transport overrides.
                    def flexible(**kwargs):
                        kwargs.setdefault("transport", httpx.MockTransport(control))
                        return cls(**kwargs)

                    with patch(
                        "pd_barrier.runner.httpx.AsyncClient", side_effect=flexible
                    ):
                        result = await run_case(args, 128, 8, 1)
        return result

    async def test_both_connectors_barrier_and_output_metrics(self):
        for connector in ("kvaf", "mooncake"):
            with self.subTest(connector=connector):
                r = await self.run_fake(connector)
                self.assertEqual(r["status"], "PASSED", r.get("error"))
                self.assertEqual(r["performance"]["batch_status"], "TARGET_MET")
                self.assertIsNotNone(r["performance"]["global_decode_tps"])
                self.assertEqual(r["performance"]["mtp_acceptance"], 1 / 3)

    async def test_capacity_rejected_before_prefill(self):
        r = await self.run_fake("kvaf", True)
        self.assertEqual(r["status"], "SKIPPED_CAPACITY")
