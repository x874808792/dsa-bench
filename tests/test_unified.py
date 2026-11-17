import asyncio
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
import httpx
import yaml
from dsa_bench.config import load, template, SCENARIOS, endpoints
from dsa_bench.data import prepare
from dsa_bench.client import request
from dsa_bench.metrics import client_window, parse_mtp, mtp_delta, snapshot
from dsa_bench.reporting import render
from dsa_bench.install import install, PLATFORM, CONNECTOR
from dsa_bench.runtime import prepare as prepare_runtime, service_config
from dsa_bench.workflows import plain_case
from dsa_bench.cli import main


def config(root, scenario="native-apc"):
    raw = template(scenario)
    raw["metrics"] = {"mtp_urls": []}
    for role in raw["topology"].values():
        role["dp"] = 2
    raw["test"] = {
        "input": [128],
        "output": [8],
        **(
            {"concurrency": [2], "requests": 4}
            if scenario.endswith("-lb")
            else {"batch": [1]}
        ),
    }
    path = Path(root) / "bench.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load(path)


def sse(body, cached=128):
    n = body["max_tokens"]
    chunks = [{"choices": [{"delta": {"role": "assistant"}}]}]
    for i in range(0, n, 3):
        chunks.append(
            {
                "choices": [
                    {
                        "delta": {"reasoning_content": "reason"},
                        "token_ids": list(range(min(3, n - i))),
                    }
                ]
            }
        )
    chunks.append(
        {
            "usage": {
                "prompt_tokens": len(body["prompt"]),
                "completion_tokens": n,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
        }
    )
    return (
        "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
    )


class ConfigTests(unittest.TestCase):
    def test_five_scenarios_roundtrip_and_no_file_mutation(self):
        with tempfile.TemporaryDirectory() as t:
            for scenario in SCENARIOS:
                c = config(t, scenario)
                path = Path(c["_config_path"])
                before = path.read_bytes()
                changed = load(path, {"input": "256,512", "repeat": 2})
                self.assertEqual(changed["test"]["input"], [256, 512])
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(c["test"]["input"], [128])

    def test_bad_config_and_semantic_scope(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t, "kvaf-lb")
            path = Path(c["_config_path"])
            with self.assertRaisesRegex(ValueError, "concurrency"):
                load(path, {"batch": "1"})
            raw = yaml.safe_load(path.read_text())
            raw["test"]["requets"] = 2
            path.write_text(yaml.safe_dump(raw))
            with self.assertRaisesRegex(ValueError, "unknown"):
                load(path)

    def test_port_routes_and_short_lengths(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t, "mooncake-barrier")
            self.assertEqual(
                endpoints(c["topology"]["decode"]),
                ["http://141.62.38.24:8300", "http://141.62.38.24:8301"],
            )
            raw = yaml.safe_load(Path(c["_config_path"]).read_text())
            raw["topology"]["decode"]["max_model_len"] = 128
            Path(c["_config_path"]).write_text(yaml.safe_dump(raw))
            with self.assertRaisesRegex(ValueError, "max_model_len"):
                load(c["_config_path"])

    def test_data_independence_length_no_silent_truncation(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t)
            p = Path(t) / "input.jsonl"
            p.write_text(
                "\n".join(json.dumps({"prompt_token_ids": [i] * 130}) for i in (3, 4))
            )
            c["data"].update(source="jsonl", path=str(p))
            with self.assertRaisesRegex(ValueError, "length"):
                prepare(c, 2, 128, t)
            c["data"]["length_policy"] = "truncate"
            rows, path, hashes = prepare(c, 2, 128, t)
            self.assertEqual(len(rows[0]), 128)
            self.assertEqual(len(set(hashes)), 2)
            p.write_text(
                "\n".join(json.dumps({"prompt_token_ids": [3] * 128}) for _ in range(2))
            )
            with self.assertRaisesRegex(ValueError, "unique"):
                prepare(c, 2, 128, t)

    def test_service_config_lb_does_not_enable_barrier(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t, "kvaf-lb")
            p = prepare_runtime(c)
            first = p.read_bytes()
            prepare_runtime(c)
            self.assertEqual(first, p.read_bytes())
            _, runtime = service_config(c["_config_path"])
            self.assertNotIn("barrier", runtime)
            service_config.cache_clear()

    def test_cli_init_and_config_unchanged(self):
        with tempfile.TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            p = Path(t) / "bench.yaml"
            self.assertEqual(
                main(["init", "--config", str(p), "--scenario", "kvaf-barrier"]), 0
            )
            before = p.read_bytes()
            self.assertEqual(main(["init", "--config", str(p)]), 1)
            self.assertEqual(before, p.read_bytes())


class MetricTests(unittest.TestCase):
    def test_mtp_token_weighted_and_reset(self):
        text = 'vllm:spec_decode_num_draft_tokens{engine="0"} 12\nvllm:spec_decode_num_accepted_tokens{engine="0"} 3\n'
        before = {("url", k): 0 for k in parse_mtp(text)}
        after = {("url", k): v for k, v in parse_mtp(text).items()}
        self.assertEqual(mtp_delta(before, after)["acceptance"], 0.25)
        self.assertIsNone(mtp_delta(after, before)["acceptance"])

    def test_position_counter_and_no_token_denominator_guess(self):
        text = 'vllm:spec_decode_num_accepted_tokens_per_pos{engine="0",position="0"} 3\nvllm:spec_decode_num_accepted_tokens_per_pos{engine="0",position="1"} 2'
        self.assertEqual(list(parse_mtp(text).values()), [5])

    def test_real_mtp_output_deltas_not_chunks(self):
        r = {
            "output_events": [[0, 1], [0.012, 3], [0.024, 3]],
            "usage": {"completion_tokens": 7},
        }
        s = client_window([r], 0)
        self.assertAlmostEqual(s["tpot_ms"]["mean"], 4)
        self.assertEqual(s["output_tokens"], 6)
        r["usage"]["completion_tokens"] = 8
        self.assertEqual(client_window([r], 0)["status"], "UNAVAILABLE")

    def test_short_verbose_views_do_not_mutate(self):
        r = {"scenario": "kvaf-lb", "status": "PASSED", "config": {}, "requests": []}
        before = copy.deepcopy(r)
        self.assertNotIn("Rank 指标", render(r))
        self.assertIn("Rank 指标", render(r, True))
        self.assertEqual(r, before)


class InstallerTests(unittest.TestCase):
    def make(self, t):
        root = Path(t)
        p = root / PLATFORM
        p.parent.mkdir(parents=True)
        p.write_text(
            "def _setup_worker_and_scheduler(vllm_config):\n    x = 1\n\ndef other():\n    return 42\n"
        )
        q = root / CONNECTOR
        q.parent.mkdir(parents=True)
        q.write_text(
            "class Connector:\n    def bind_pd_backend(self):\n        pc = self.config\n        self.worker = (self.is_producer, pc.data_parallel_rank)\n"
        )
        return root, p, q

    def test_install_atomic_preflight_idempotence_and_restore(self):
        with tempfile.TemporaryDirectory() as t:
            root, p, q = self.make(t)
            before = (p.read_text(), q.read_text())
            q.write_text("bad syntax !!!")
            with self.assertRaises(SyntaxError):
                install(root, "kvaf")
            self.assertEqual(p.read_text(), before[0])
            q.write_text(before[1])
            diff = install(root, "kvaf", check=True)
            self.assertIn("DSA_BENCH_BEGIN", diff)
            self.assertEqual(p.read_text(), before[0])
            install(root, "kvaf")
            saved = p.read_text()
            install(root, "kvaf")
            self.assertEqual(saved, p.read_text())
            install(root, "kvaf", restore=True)
            self.assertEqual((p.read_text(), q.read_text()), before)

    def test_unrelated_edits_preserved_and_restore_refuses_new_edits(self):
        with tempfile.TemporaryDirectory() as t:
            root, p, q = self.make(t)
            install(root, "mooncake")
            self.assertIn("return 42", p.read_text())
            p.write_text(p.read_text() + "# newer user edit\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                install(root, "mooncake", restore=True)
            self.assertIn("newer user edit", p.read_text())

    def test_legacy_hook_upgrade(self):
        with tempfile.TemporaryDirectory() as t:
            root, p, q = self.make(t)
            p.write_text(
                "def _setup_worker_and_scheduler(vllm_config):\n    x = 1\n    from pd_barrier.integration import configure\n    configure(vllm_config)\n"
            )
            install(root, "mooncake")
            self.assertNotIn("from pd_barrier.integration", p.read_text())


class ClientWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_apc_warmup_affinity_and_mtp_stream(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t)
            seen = []

            async def backend(req):
                b = json.loads(req.content)
                seen.append((b, req.headers.get("X-data-parallel-rank")))
                return httpx.Response(200, content=sse(b).encode())

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(backend)
            ) as http:
                r = await plain_case(
                    c, [[1] * 128, [2] * 128], 8, 1, "case", lambda _: None, http
                )
            self.assertEqual(r["status"], "PASSED")
            self.assertEqual(len(seen), 4)
            self.assertEqual(seen[0][0]["cache_salt"], seen[2][0]["cache_salt"])
            self.assertEqual(seen[0][1], seen[2][1])
            self.assertEqual(sum(n for _, n in r["requests"][0]["output_events"]), 8)

    async def test_native_apc_missing_hits_fails_but_keeps_metrics(self):
        with tempfile.TemporaryDirectory() as t:
            c = config(t)

            async def backend(req):
                return httpx.Response(
                    200, content=sse(json.loads(req.content), cached=0).encode()
                )

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(backend)
            ) as http:
                r = await plain_case(
                    c, [[1] * 128, [2] * 128], 8, 1, "case", lambda _: None, http
                )
            self.assertEqual(r["status"], "FAILED")
            self.assertEqual(r["client"]["successful"], 2)

    async def test_lb_never_pins_rank_and_bounds_concurrency(self):
        with tempfile.TemporaryDirectory() as t:
            for scenario in ("kvaf-lb", "mooncake-lb"):
                c = config(t, scenario)
                active = peak = 0

                async def backend(req):
                    nonlocal active, peak
                    self.assertNotIn("X-data-parallel-rank", req.headers)
                    self.assertNotIn("X-PD-Decode-Rank", req.headers)
                    active += 1
                    peak = max(peak, active)
                    await asyncio.sleep(0.001)
                    active -= 1
                    return httpx.Response(
                        200, content=sse(json.loads(req.content)).encode()
                    )

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(backend)
                ) as http:
                    r = await plain_case(
                        c,
                        [[i] * 128 for i in range(4)],
                        8,
                        2,
                        "lb",
                        lambda _: None,
                        http,
                    )
                self.assertEqual(r["status"], "PASSED")
                self.assertEqual(peak, 2)
                self.assertEqual(r["batch_status"], "NOT_APPLICABLE")

    async def test_empty_or_truncated_stream_not_success(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, content=b"data: [DONE]\n\n")
            )
        ) as c:
            r = await request(c, "http://d", "glm", [1], 2, "r")
        self.assertEqual(r["status"], "FAILED")

    async def test_duplicate_metrics_exporters_not_double_counted(self):
        text = 'vllm:spec_decode_num_draft_tokens{engine="0"} 3\nvllm:spec_decode_num_accepted_tokens{engine="0"} 1'
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, text=text))
        ) as c:
            with self.assertRaisesRegex(ValueError, "duplicate"):
                await snapshot(c, ["http://d0", "http://d1"])
