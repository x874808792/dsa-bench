"""Unit tests for scripts/benchmark_native_apc.py.

Run from the repository root after placing the runner in scripts/:
    python -m unittest discover -s tests -p 'test_benchmark_native_apc.py' -v
"""
from __future__ import annotations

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
import benchmark_native_apc as native  # type: ignore  # noqa: E402


def make_config(**overrides):
    values = dict(
        base_url="http://127.0.0.1:8000",
        api_key="EMPTY",
        model="glm-5.3",
        max_model_len=132096,
        max_num_batched_tokens=4096,
        max_num_seqs=8,
        mtp_tokens=3,
        output_tokens=512,
        data_parallel_size=1,
        levels=(1, 2, 4, 5),
        prompt_variant_stride=8,
        repeat_prompt_per_card=False,
        request_timeout_seconds=3000,
        staged_prefix_warmup=False,
        prefix_cache_verification=bench.PREFIX_CACHE_VERIFICATION_BEST_EFFORT,
        prefix_catalog_capacity_blocks=0,
        dsa_sparse_activation_tokens=6144,
        cudagraph_capture_rows=(1, 2, 4, 8),
        decode_telemetry_root=None,
        node_count=1,
        allow_approximate_sse_decode_metrics=False,
        prompt_jsonl=None,
        prompt_jsonl_field="question",
        prompt_dataset_length_policy="truncate",
    )
    values.update(overrides)
    return bench.ServiceConfig(**values)


def make_result(
    *,
    case_id="L1-DP0-R1",
    dp_rank=0,
    prompt_tokens=131072,
    completion_tokens=512,
    cached_tokens=130560,
    events=None,
    started_at=100.0,
):
    if events is None:
        events = [(float(i), 1) for i in range(1, completion_tokens + 1)]
    return SimpleNamespace(
        case_id=case_id,
        dp_rank=dp_rank,
        status="ok",
        http_status=200,
        error="",
        started_at=started_at,
        ttft_ms=1.0,
        total_ms=1000.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stream_token_events=list(events),
        cached_tokens=cached_tokens,
        prefix_cache_telemetry_error="",
    )


class NativeAPCSweepArgumentTests(unittest.TestCase):
    def test_parse_comma_separated_input_lengths(self):
        self.assertEqual(native.parse_token_lengths("65536,131072", option_name="--input"), (65536, 131072))

    def test_parse_output_length(self):
        self.assertEqual(native.parse_token_lengths("1024", option_name="--output"), (1024,))

    def test_token_lengths_reject_duplicates_and_empty_items(self):
        with self.assertRaises(bench.TestError):
            native.parse_token_lengths("65536,65536", option_name="--input")
        with self.assertRaises(bench.TestError):
            native.parse_token_lengths("65536,,131072", option_name="--input")

    def test_derive_client_max_model_len(self):
        self.assertEqual(native.derive_client_max_model_len(65536, 1024, 3, 4096), 66563)
        self.assertEqual(native.derive_client_max_model_len(131072, 1024, 3, 4096), 132099)

    def test_unaligned_input_is_rejected(self):
        with self.assertRaises(bench.TestError):
            native.derive_client_max_model_len(65537, 1024, 3, 4096)

    def test_update_env_text_preserves_unrelated_entries(self):
        original = "# comment\nMAX_MODEL_LEN=133120\nA5_BENCH_OUTPUT_TOKENS=512\nOTHER=value\n"
        updated = native.update_env_text(
            original,
            {
                "MAX_MODEL_LEN": 66563,
                "A5_BENCH_OUTPUT_TOKENS": 1024,
                "A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS": 65536,
            },
        )
        values = native.parse_env_text(updated)
        self.assertEqual(values["MAX_MODEL_LEN"], "66563")
        self.assertEqual(values["A5_BENCH_OUTPUT_TOKENS"], "1024")
        self.assertEqual(values["A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS"], "65536")
        self.assertEqual(values["OTHER"], "value")
        self.assertIn("# comment", updated)

    def test_input_output_sweep_runs_each_case_and_restores_env(self):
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
            (root / "scripts").mkdir()
            env_path = root / ".env"
            env_path.write_text(original_env, encoding="utf-8")
            original_bench_path = getattr(bench, "__file__", None)
            bench.__file__ = str(root / "scripts" / "benchmark.py")
            calls = []

            def fake_run(command, *, env, check):
                calls.append((list(command), dict(env), env_path.read_text(encoding="utf-8")))
                return SimpleNamespace(returncode=0)

            args = SimpleNamespace(
                input_tokens="65536,131072",
                output_tokens="1024",
                expected_prompt_tokens=None,
                batch_sizes="1",
                decode_warmup_tokens=8,
                max_uncached_tokens=512,
                keep_env=False,
            )
            try:
                with mock.patch.object(native.subprocess, "run", side_effect=fake_run):
                    self.assertEqual(native.run_input_output_sweep(args), 0)
            finally:
                if original_bench_path is None:
                    delattr(bench, "__file__")
                else:
                    bench.__file__ = original_bench_path

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1]["MAX_MODEL_LEN"], "66563")
            self.assertEqual(calls[0][1]["A5_BENCH_OUTPUT_TOKENS"], "1024")
            self.assertEqual(calls[0][1]["A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS"], "65536")
            self.assertEqual(calls[1][1]["MAX_MODEL_LEN"], "132099")
            self.assertEqual(calls[1][1]["A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS"], "131072")
            self.assertIn("--expected-prompt-tokens", calls[0][0])
            self.assertEqual(env_path.read_text(encoding="utf-8"), original_env)


class NativeAPCPromptTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(levels=(1, 2, 4, 5), prompt_variant_stride=8)
        self.source = bench.PromptSource(seed=(101, 202, 303, 404), marker=404)

    def test_synthetic_prompt_variants_are_distinct(self):
        native.validate_unique_prompt_variants(self.config, self.source, (1, 2, 4, 5))

    def test_same_variant_is_deterministic_for_warmup_and_measurement(self):
        prompt_tokens = bench.benchmark_prompt_tokens(self.config)
        warm_prompt = bench.build_prompt(
            self.config, self.source, prompt_tokens=prompt_tokens, variant=3, use_dataset=False
        )
        measured_prompt = bench.build_prompt(
            self.config, self.source, prompt_tokens=prompt_tokens, variant=3, use_dataset=False
        )
        self.assertEqual(warm_prompt, measured_prompt)

    def test_repeat_prompt_mode_is_rejected(self):
        config = make_config(repeat_prompt_per_card=True)
        with self.assertRaises(bench.TestError):
            native.validate_native_apc_config(
                config,
                expected_prompt_tokens=131072,
                decode_warmup_tokens=8,
                max_uncached_tokens=512,
            )

    def test_wrong_prompt_length_is_rejected(self):
        config = make_config(max_model_len=128000)
        with self.assertRaises(bench.TestError):
            native.validate_native_apc_config(
                config,
                expected_prompt_tokens=131072,
                decode_warmup_tokens=8,
                max_uncached_tokens=512,
            )


class NativeAPCCacheValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(levels=(1,))

    def test_near_complete_cache_hit_passes(self):
        result = make_result(cached_tokens=130560)
        summary = native.validate_native_apc_hits(
            self.config, level=1, results=[result], max_uncached_tokens=512
        )
        self.assertEqual(summary["minimum_cached_tokens_required"], 130560)
        self.assertEqual(summary["minimum_cached_tokens_observed"], 130560)

    def test_cache_miss_fails_closed(self):
        result = make_result(cached_tokens=130559)
        with self.assertRaises(bench.TestError):
            native.validate_native_apc_hits(
                self.config, level=1, results=[result], max_uncached_tokens=512
            )

    def test_missing_cached_tokens_fails_closed(self):
        result = make_result(cached_tokens=None)
        with self.assertRaises(bench.TestError):
            native.validate_native_apc_hits(
                self.config, level=1, results=[result], max_uncached_tokens=512
            )


class NativeAPCTPOTTests(unittest.TestCase):
    def test_tpot_uses_common_window_after_every_request_warmup(self):
        events = [(float(i * 10), 1) for i in range(1, 13)]
        results = [
            make_result(case_id="A1", completion_tokens=12, events=events, started_at=100.0),
            make_result(case_id="A2", completion_tokens=12, events=events, started_at=100.005),
        ]
        summary = native.summarize_steady_tpot(results, decode_warmup_tokens=8)
        self.assertEqual(summary["metric"], "client_sse_steady_state_tpot")
        self.assertAlmostEqual(summary["p50_ms"], 10.0, places=6)
        self.assertAlmostEqual(summary["p99_ms"], 10.0, places=6)
        self.assertAlmostEqual(summary["common_window_ms"], 35.0, places=6)
        self.assertEqual(summary["sampled_token_intervals"], 6)

    def test_no_common_window_fails(self):
        result = make_result(
            case_id="A1",
            completion_tokens=8,
            events=[(10.0, 8)],
        )
        with self.assertRaises(bench.TestError):
            native.summarize_steady_tpot([result], decode_warmup_tokens=8)


class NativeAPCMetricsParserTests(unittest.TestCase):
    def test_parse_vllm_ascend_rc2_spec_decode_metrics_sums_engines(self):
        text = """# TYPE vllm:spec_decode_num_drafts counter
vllm:spec_decode_num_drafts{model_name="glm",engine="0"} 10
vllm:spec_decode_num_drafts{model_name="glm",engine="1"} 5
# TYPE vllm:spec_decode_num_draft_tokens counter
vllm:spec_decode_num_draft_tokens{model_name="glm",engine="0"} 30
vllm:spec_decode_num_draft_tokens{model_name="glm",engine="1"} 15
# TYPE vllm:spec_decode_num_accepted_tokens counter
vllm:spec_decode_num_accepted_tokens{model_name="glm",engine="0"} 18
vllm:spec_decode_num_accepted_tokens{model_name="glm",engine="1"} 9
# TYPE vllm:spec_decode_num_accepted_tokens_per_pos counter
vllm:spec_decode_num_accepted_tokens_per_pos{position="0",engine="0"} 8
vllm:spec_decode_num_accepted_tokens_per_pos{position="0",engine="1"} 4
vllm:spec_decode_num_accepted_tokens_per_pos{position="1",engine="0"} 6
vllm:spec_decode_num_accepted_tokens_per_pos{position="1",engine="1"} 3
vllm:spec_decode_num_accepted_tokens_per_pos{position="2",engine="0"} 4
vllm:spec_decode_num_accepted_tokens_per_pos{position="2",engine="1"} 2
"""
        parsed = native.parse_mtp_metrics_text(text, num_speculative_tokens=3)
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["draft_steps"], 15)
        self.assertEqual(parsed["draft_tokens"], 45)
        self.assertEqual(parsed["accepted_tokens"], 27)
        self.assertEqual(parsed["accepted_tokens_per_position"], [12, 9, 6])
        self.assertEqual(parsed["engine_label_values"], ["0", "1"])

    def test_mtp_acceptance_is_computed_from_counter_deltas(self):
        before = {
            "status": "ok", "reason": "", "draft_steps": 100.0, "draft_tokens": 300.0,
            "accepted_tokens": 150.0, "accepted_tokens_per_position": [80.0, 45.0, 25.0],
            "engine_label_values": [str(i) for i in range(16)],
            "metrics_found": {"draft_steps": True, "draft_tokens": True, "accepted_tokens": True, "accepted_per_position": True},
        }
        after = {
            "status": "ok", "reason": "", "draft_steps": 110.0, "draft_tokens": 330.0,
            "accepted_tokens": 170.0, "accepted_tokens_per_position": [88.0, 51.0, 31.0],
            "engine_label_values": [str(i) for i in range(16)],
            "metrics_found": {"draft_steps": True, "draft_tokens": True, "accepted_tokens": True, "accepted_per_position": True},
        }
        summary = native.summarize_mtp_acceptance(
            before, after, num_speculative_tokens=3, expected_dp_size=16
        )
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["draft_steps"], 10)
        self.assertEqual(summary["draft_tokens"], 30)
        self.assertEqual(summary["accepted_draft_tokens"], 20)
        self.assertAlmostEqual(summary["mtp_acceptance_rate_pct"], 20 / 30 * 100)
        self.assertEqual(summary["accepted_tokens_per_position"], [8, 6, 6])
        self.assertAlmostEqual(summary["first_position_acceptance_rate_pct"], 80.0)
        self.assertTrue(summary["engine_coverage_verified"])

    def test_parse_prometheus_total_suffix_aliases(self):
        text = """vllm:spec_decode_num_drafts_total{engine="0"} 12
vllm:spec_decode_num_draft_tokens_total{engine="0"} 36
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 18
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0",engine="0"} 10
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="1",engine="0"} 6
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="2",engine="0"} 2
"""
        parsed = native.parse_mtp_metrics_text(text, num_speculative_tokens=3)
        self.assertEqual(parsed["draft_steps"], 12)
        self.assertEqual(parsed["draft_tokens"], 36)
        self.assertEqual(parsed["accepted_tokens"], 18)
        self.assertEqual(parsed["accepted_tokens_per_position"], [10, 6, 2])

    def test_mtp_acceptance_reports_unavailable_if_metrics_missing(self):
        summary = native.summarize_mtp_acceptance(
            {"status": "unavailable", "reason": "metrics endpoint returned 404"},
            {"status": "unavailable", "reason": "metrics endpoint returned 404"},
            num_speculative_tokens=3,
            expected_dp_size=16,
        )
        self.assertEqual(summary["status"], "unavailable")
        self.assertIn("baseline metrics unavailable", summary["reason"])

    def test_metrics_url_strips_openai_v1_suffix(self):
        self.assertEqual(native._metrics_url("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/metrics")


class NativeAPCTTFTDecodeTPSTests(unittest.TestCase):
    def test_ttft_and_decode_tps_summary(self):
        # One request per DP rank. Both requests have a common 800 ms
        # all-DP window and emit five tokens in the final SSE event.
        results = [
            make_result(
                case_id="A1",
                dp_rank=0,
                completion_tokens=10,
                events=[(0.0, 5), (800.0, 5)],
                started_at=100.0,
            ),
            make_result(
                case_id="A2",
                dp_rank=1,
                completion_tokens=10,
                events=[(0.0, 5), (800.0, 5)],
                started_at=100.0,
            ),
        ]
        results[0].ttft_ms = 100.0
        results[0].total_ms = 1000.0
        results[1].ttft_ms = 200.0
        results[1].total_ms = 1100.0

        summary = native.summarize_ttft_and_decode_tps(
            results,
            batch_size_per_dp_rank=1,
            data_parallel_size=2,
        )

        self.assertEqual(summary["ttft_ms"]["p50"], 150.0)

        decode = summary["decode_tps"]
        self.assertEqual(decode["source"], "client_sse")
        self.assertAlmostEqual(decode["full_batch_window_ms"], 800.0)
        self.assertAlmostEqual(decode["tpot_ms"]["avg"], 160.0)
        self.assertAlmostEqual(decode["tpot_ms"]["p99"], 160.0)
        self.assertAlmostEqual(decode["tps"]["per_card_median"], 6.25)
        self.assertAlmostEqual(decode["tps"]["per_card_p99"], 6.25)
        self.assertAlmostEqual(decode["tps"]["global"], 12.5)
        self.assertAlmostEqual(decode["per_dp"]["0"]["tps_from_tpot_avg"], 6.25)
        self.assertAlmostEqual(decode["per_dp"]["1"]["tps_from_tpot_avg"], 6.25)

    def test_decode_tps_rejects_invalid_sse_window(self):
        result = make_result(
            case_id="BAD",
            dp_rank=0,
            completion_tokens=10,
            events=[(10.0, 5), (10.0, 5)],
        )
        with self.assertRaises(bench.TestError):
            native.summarize_ttft_and_decode_tps(
                [result],
                batch_size_per_dp_rank=1,
                data_parallel_size=1,
            )


class NativeAPCCliTests(unittest.TestCase):
    def test_batch_sizes_parser(self):
        self.assertEqual(native.parse_batch_sizes("1,2,4,5"), (1, 2, 4, 5))
        with self.assertRaises(bench.TestError):
            native.parse_batch_sizes("1,5,4")
        with self.assertRaises(bench.TestError):
            native.parse_batch_sizes("1,0,4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
