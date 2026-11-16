"""Unit tests for Native APC PD-disaggregated Phase 1 support.

Run inside the existing benchmark repository (where scripts/benchmark.py exists):
    python -m unittest discover -s tests -p 'test_benchmark_native_apc_pd.py' -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import benchmark as bench  # type: ignore  # noqa: E402
import benchmark_native_apc as entry  # type: ignore  # noqa: E402
import benchmark_native_apc_native as native  # type: ignore  # noqa: E402
import benchmark_native_apc_pd as pd  # type: ignore  # noqa: E402


def make_config(**overrides):
    values = dict(
        base_url="http://proxy:9000",
        api_key="EMPTY",
        model="glm-5.3",
        max_model_len=132096,
        max_num_batched_tokens=4096,
        max_num_seqs=4,
        mtp_tokens=3,
        output_tokens=12,
        data_parallel_size=2,
        levels=(1,),
        prompt_variant_stride=4,
        repeat_prompt_per_card=False,
        request_timeout_seconds=3000,
        staged_prefix_warmup=False,
        prefix_cache_verification=bench.PREFIX_CACHE_VERIFICATION_BEST_EFFORT,
        prefix_catalog_capacity_blocks=0,
        dsa_sparse_activation_tokens=6144,
        cudagraph_capture_rows=(1, 2, 4),
        decode_telemetry_root=None,
        node_count=2,
        allow_approximate_sse_decode_metrics=True,
        prompt_jsonl=None,
        prompt_jsonl_field="question",
        prompt_dataset_length_policy="truncate",
    )
    values.update(overrides)
    return bench.ServiceConfig(**values)


def make_pd_config(**overrides):
    values = dict(
        proxy_url="http://proxy:9000",
        prefill_tokenize_url="http://p:8100",
        decode_metrics_urls=("http://d:8200",),
        expected_d_engine_count=2,
        prefill_dp_size=2,
        decode_dp_size=2,
        rank_routing_enabled=True,
        prefill_affinity_enabled=True,
    )
    values.update(overrides)
    return values


def make_result(case_id: str, dp_rank: int, prompt_tokens: int):
    events = [(float(i), 1) for i in range(12)]
    return SimpleNamespace(
        case_id=case_id,
        dp_rank=dp_rank,
        status="ok",
        http_status=200,
        error="",
        started_at=100.0,
        ttft_ms=0.5,
        total_ms=15.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=12,
        stream_token_events=events,
        cached_tokens=prompt_tokens - 512,
        prefix_cache_telemetry_error="",
    )


class PDEndpointTests(unittest.TestCase):
    def test_parse_comma_and_semicolon_endpoint_list(self):
        self.assertEqual(
            pd.parse_endpoint_list(
                "http://d1:8200, http://d2:8200/;http://d3:8200",
                option_name="D metrics",
            ),
            ("http://d1:8200", "http://d2:8200", "http://d3:8200"),
        )

    def test_rejects_endpoint_suffixes(self):
        for url in ("http://p:8100/v1", "http://d:8200/metrics", "http://p:8100/tokenize"):
            with self.subTest(url=url), self.assertRaises(pd.PDNativeAPCError):
                pd.parse_endpoint_list(url, option_name="endpoint")

    def test_rejects_duplicate_endpoint(self):
        with self.assertRaises(pd.PDNativeAPCError):
            pd.parse_endpoint_list("http://d:8200,http://d:8200/", option_name="D metrics")


class PDRoutingModeTests(unittest.TestCase):
    def test_load_balance_mode_does_not_require_rank_patch_or_affinity(self):
        pd_config = make_pd_config(rank_routing_enabled=False, prefill_affinity_enabled=False)
        pd.validate_pd_mode_config(make_config(), pd_config, mode="load-balance")

    def test_dp_rank_requires_proxy_rank_forwarding_and_prefill_affinity(self):
        config = make_config()
        with self.assertRaisesRegex(pd.PDNativeAPCError, "RANK_ROUTING_ENABLED"):
            pd.validate_pd_mode_config(
                config,
                make_pd_config(rank_routing_enabled=False),
                mode="dp-rank",
            )
        with self.assertRaisesRegex(pd.PDNativeAPCError, "PREFILL_AFFINITY_ENABLED"):
            pd.validate_pd_mode_config(
                config,
                make_pd_config(prefill_affinity_enabled=False),
                mode="dp-rank",
            )

    def test_dp_rank_requires_equal_configured_p_and_d_dp_sizes(self):
        with self.assertRaisesRegex(pd.PDNativeAPCError, "backend DP sizes"):
            pd.validate_pd_mode_config(
                make_config(),
                make_pd_config(prefill_dp_size=1, decode_dp_size=2),
                mode="dp-rank",
            )

    def test_dp_rank_accepts_matching_p_and_d_dp_sizes(self):
        pd.validate_pd_mode_config(
            make_config(), make_pd_config(), mode="dp-rank"
        )

    def test_load_balance_strips_rank_header(self):
        def original(_config, *, dp_rank=None, request_id=None):
            headers = {"Authorization": "Bearer EMPTY"}
            if dp_rank is not None:
                headers["X-data-parallel-rank"] = str(dp_rank)
            if request_id:
                headers["X-Request-Id"] = request_id
            return headers

        wrapped = pd.make_pd_headers(original, mode="load-balance")
        headers = wrapped(make_config(), dp_rank=3, request_id="req-3")
        self.assertNotIn("X-data-parallel-rank", headers)
        self.assertEqual(headers["X-Request-Id"], "req-3")

    def test_dp_rank_preserves_rank_header(self):
        def original(_config, *, dp_rank=None, request_id=None):
            return {"X-data-parallel-rank": str(dp_rank), "X-Request-Id": request_id}

        wrapped = pd.make_pd_headers(original, mode="dp-rank")
        self.assertEqual(
            wrapped(make_config(), dp_rank=7, request_id="req-7")["X-data-parallel-rank"],
            "7",
        )

    def test_dp_rank_adds_stable_prompt_affinity_user(self):
        def original(_config, _source, *, max_tokens=None, variant=0):
            return json.dumps({"prompt": [1, 2], "max_tokens": max_tokens}).encode()

        wrapped = pd.make_pd_completion_payload(original, mode="dp-rank")
        warm = json.loads(wrapped(make_config(), object(), max_tokens=1, variant=18))
        measured = json.loads(wrapped(make_config(), object(), max_tokens=12, variant=18))
        other = json.loads(wrapped(make_config(), object(), max_tokens=12, variant=19))
        self.assertEqual(warm["user"], measured["user"])
        self.assertNotEqual(measured["user"], other["user"])

    def test_load_balance_does_not_inject_affinity_user(self):
        def original(_config, _source, *, max_tokens=None, variant=0):
            return json.dumps({"prompt": [1, 2], "max_tokens": max_tokens}).encode()

        wrapped = pd.make_pd_completion_payload(original, mode="load-balance")
        payload = json.loads(wrapped(make_config(), object(), max_tokens=12, variant=2))
        self.assertNotIn("user", payload)

    def test_load_balance_result_is_labeled_as_logical_lane(self):
        result = make_result("L1-DP3-R1", 3, 131072)
        serialized = pd.pd_result_json(result, mode="load-balance")
        self.assertEqual(serialized["logical_lane"], 3)
        self.assertIsNone(serialized["dp_rank"])
        self.assertIn("LANE3", serialized["case_id"])

    def test_dp_rank_result_keeps_physical_rank(self):
        result = make_result("L1-DP3-R1", 3, 131072)
        serialized = pd.pd_result_json(result, mode="dp-rank")
        self.assertEqual(serialized["dp_rank"], 3)
        self.assertNotIn("logical_lane", serialized)


class PDMetricsAggregationTests(unittest.TestCase):
    def test_aggregates_disjoint_decode_metrics_endpoints(self):
        common_found = {
            "draft_steps": True,
            "draft_tokens": True,
            "accepted_tokens": True,
            "accepted_per_position": True,
        }
        snapshots = [
            {
                "status": "ok", "draft_steps": 10, "draft_tokens": 30,
                "accepted_tokens": 20, "accepted_tokens_per_position": [9, 7, 4],
                "engine_label_values": ["0", "1"], "metrics_found": common_found,
            },
            {
                "status": "ok", "draft_steps": 5, "draft_tokens": 15,
                "accepted_tokens": 10, "accepted_tokens_per_position": [4, 3, 3],
                "engine_label_values": ["0"], "metrics_found": common_found,
            },
        ]
        result = pd.aggregate_mtp_snapshots(
            snapshots,
            urls=("http://d1:8200", "http://d2:8200"),
            num_speculative_tokens=3,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["draft_steps"], 15)
        self.assertEqual(result["draft_tokens"], 45)
        self.assertEqual(result["accepted_tokens"], 30)
        self.assertEqual(result["accepted_tokens_per_position"], [13, 10, 7])
        self.assertEqual(len(result["engine_label_values"]), 3)

    def test_partial_metrics_failure_fails_closed(self):
        result = pd.aggregate_mtp_snapshots(
            [
                {"status": "ok", "draft_steps": 1},
                {"status": "unavailable", "reason": "HTTP 503"},
            ],
            urls=("http://d1:8200", "http://d2:8200"),
            num_speculative_tokens=3,
        )
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("HTTP 503", result["reason"])


class PDRunModeTests(unittest.TestCase):
    def _run_mode(self, mode: str):
        config = make_config()
        prompt_tokens = bench.benchmark_prompt_tokens(config)
        results = [
            make_result(f"L1-DP{rank}-R1", rank, prompt_tokens)
            for rank in range(config.data_parallel_size)
        ]
        source = bench.PromptSource(seed=(1, 2, 3), marker=3)
        warmup = SimpleNamespace(results=[])
        calls = {"warmup": 0, "cache_validate": 0, "tokenize_urls": [], "headers": [], "payloads": []}

        with tempfile.TemporaryDirectory() as tmp:
            scripts_dir = Path(tmp) / "scripts"
            scripts_dir.mkdir()
            fake_benchmark_file = scripts_dir / "benchmark.py"
            fake_benchmark_file.write_text("# test fixture\n", encoding="utf-8")
            old_bench_file = bench.__file__
            bench.__file__ = str(fake_benchmark_file)

            def fake_load_prompt_source(current_config):
                calls["tokenize_urls"].append(current_config.base_url)
                return source

            def fake_run_level(current_config, level, current_source):
                # Exercise the patched header/payload adapters exactly as the
                # real benchmark's call_stream/completion_payload path would.
                for rank in range(current_config.data_parallel_size):
                    headers = bench.headers(current_config, dp_rank=rank, request_id=f"r{rank}")
                    calls["headers"].append(headers)
                    body = bench.completion_payload(
                        current_config, current_source, max_tokens=current_config.output_tokens,
                        variant=rank * current_config.prompt_variant_stride,
                    )
                    calls["payloads"].append(json.loads(body))
                return SimpleNamespace(results=results)

            def fake_warmup(current_config, level, current_source, *, warmed_prompt_variants):
                calls["warmup"] += 1
                for rank in range(current_config.data_parallel_size):
                    headers = bench.headers(current_config, dp_rank=rank, request_id=f"warm{rank}")
                    calls["headers"].append(headers)
                    body = bench.completion_payload(
                        current_config, current_source, max_tokens=1,
                        variant=rank * current_config.prompt_variant_stride,
                    )
                    calls["payloads"].append(json.loads(body))
                return warmup

            old_native_settle = native.MTP_METRICS_SETTLE_SECONDS
            native.MTP_METRICS_SETTLE_SECONDS = 0
            try:
                with (
                    mock.patch.object(bench, "wait_for_expected_model"),
                    mock.patch.object(bench, "load_prompt_source", side_effect=fake_load_prompt_source),
                    mock.patch.object(bench, "run_level", side_effect=fake_run_level),
                    mock.patch.object(bench, "run_prefix_warmup_level", side_effect=fake_warmup),
                    mock.patch.object(bench, "validate_prefix_warmup"),
                    mock.patch.object(bench, "checkout_revision", return_value="testrev"),
                    mock.patch.object(native, "validate_native_apc_config", side_effect=lambda c, **_: c),
                    mock.patch.object(native, "validate_unique_prompt_variants"),
                    mock.patch.object(native, "validate_native_apc_hits", side_effect=lambda *a, **k: calls.__setitem__("cache_validate", calls["cache_validate"] + 1) or {"requests": 2, "minimum_cached_tokens_required": prompt_tokens - 512, "minimum_cached_tokens_observed": prompt_tokens - 512, "maximum_cached_tokens_observed": prompt_tokens - 512}),
                    mock.patch.object(pd, "fetch_pd_mtp_metrics_snapshot", return_value={"status": "unavailable", "reason": "mock"}),
                    mock.patch.object(native, "summarize_mtp_acceptance", return_value={"status": "unavailable", "reason": "mock"}),
                ):
                    summary_path = pd.run_pd_native_apc_benchmark(
                        config,
                        levels=(1,),
                        pd_mode=mode,
                        decode_warmup_tokens=1,
                        max_uncached_tokens=512,
                        expected_prompt_tokens=prompt_tokens,
                        pd_config=make_pd_config(),
                    )
            finally:
                native.MTP_METRICS_SETTLE_SECONDS = old_native_settle
                bench.__file__ = old_bench_file

            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            return calls, saved

    def test_load_balance_skips_warmup_and_rank_header(self):
        calls, summary = self._run_mode("load-balance")
        self.assertEqual(calls["warmup"], 0)
        self.assertEqual(calls["cache_validate"], 0)
        self.assertEqual(calls["tokenize_urls"], ["http://p:8100"])
        self.assertTrue(all("X-data-parallel-rank" not in h for h in calls["headers"]))
        self.assertTrue(all("user" not in p for p in calls["payloads"]))
        level = summary["levels"][0]
        self.assertEqual(level["warmup"]["mode"], "disabled")
        self.assertEqual(level["prefix_cache_validation"]["status"], "not_run")
        self.assertEqual(summary["pd_mode"], "load-balance")

    def test_dp_rank_runs_warmup_and_cache_validation(self):
        calls, summary = self._run_mode("dp-rank")
        self.assertEqual(calls["warmup"], 1)
        self.assertEqual(calls["cache_validate"], 1)
        self.assertEqual(calls["tokenize_urls"], ["http://p:8100"])
        self.assertTrue(all("X-data-parallel-rank" in h for h in calls["headers"]))
        users = [p["user"] for p in calls["payloads"]]
        self.assertEqual(users[0], users[-2])  # warm-up and measured variant for DP0
        self.assertEqual(users[1], users[-1])  # warm-up and measured variant for DP1
        level = summary["levels"][0]
        self.assertEqual(level["warmup"]["mode"], "concurrent_one_token_per_dp_rank")
        self.assertEqual(level["prefix_cache_validation"]["status"], "passed")
        self.assertEqual(summary["pd_mode"], "dp-rank")




class WrapperDispatchTests(unittest.TestCase):
    def test_pd_flag_dispatches_to_pd_runner(self):
        with mock.patch.object(pd, "main", return_value=0) as pd_main:
            self.assertEqual(entry.main(["--pd-disag", "--pd-mode", "dp-rank"]), 0)
            pd_main.assert_called_once_with(["--pd-disag", "--pd-mode", "dp-rank"])

    def test_non_pd_mode_keeps_original_runner(self):
        with mock.patch.object(entry._native, "main", return_value=7) as native_main:
            self.assertEqual(entry.main(["--batch-sizes", "1,2"]), 7)
            native_main.assert_called_once_with(["--batch-sizes", "1,2"])

    def test_pd_mode_requires_pd_flag(self):
        self.assertEqual(entry.main(["--pd-mode", "dp-rank"]), 2)

    def test_parse_pd_args_uses_load_balance_default(self):
        with mock.patch.object(bench, "load_dotenv", return_value={}):
            mode, args = pd.parse_pd_args(["--pd-disag", "--batch-sizes", "1,2"])
        self.assertEqual(mode, "load-balance")
        self.assertEqual(args.batch_sizes, "1,2")

class PDSweepTests(unittest.TestCase):
    def test_input_output_sweep_preserves_pd_mode_and_restores_env(self):
        original_env = (
            "SERVED_MODEL_NAME=glm\n"
            "MAX_MODEL_LEN=133120\n"
            "MAX_NUM_BATCHED_TOKENS=4096\n"
            "MTP_NUM_SPECULATIVE_TOKENS=3\n"
            "A5_BENCH_OUTPUT_TOKENS=512\n"
            "A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS=131072\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()
            env_path = root / ".env"
            env_path.write_text(original_env, encoding="utf-8")
            old_bench_file = bench.__file__
            bench.__file__ = str(scripts / "benchmark.py")
            calls = []

            def fake_run(command, *, env, check):
                calls.append((list(command), dict(env)))
                return SimpleNamespace(returncode=0)

            args = SimpleNamespace(
                input_tokens="65536,131072",
                output_tokens="1024",
                expected_prompt_tokens=None,
                batch_sizes="1,2",
                decode_warmup_tokens=8,
                max_uncached_tokens=512,
                keep_env=False,
            )
            try:
                with mock.patch.object(pd.subprocess, "run", side_effect=fake_run):
                    result = pd.run_pd_input_output_sweep(args, pd_mode="dp-rank")
            finally:
                bench.__file__ = old_bench_file

            self.assertEqual(result, 0)
            self.assertEqual(len(calls), 2)
            for command, _env in calls:
                self.assertIn("--pd-disag", command)
                self.assertIn("--pd-mode", command)
                self.assertIn("dp-rank", command)
                self.assertIn("--batch-sizes", command)
                self.assertIn("1,2", command)
            self.assertEqual(env_path.read_text(encoding="utf-8"), original_env)


if __name__ == "__main__":
    unittest.main()
