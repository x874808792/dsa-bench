"""Regression tests for shared PD Prometheus exporters; no NPU required."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if "benchmark" not in sys.modules and importlib.util.find_spec("benchmark") is None:
    stub = ModuleType("benchmark")
    stub.TestError = type("TestError", (Exception,), {})
    sys.modules["benchmark"] = stub

import benchmark_native_apc_pd as pd
import benchmark_native_apc_native as native
from pd_round_robin import validate_proxy_contract

URL0 = "http://141.62.38.24:8090"
URL1 = "http://141.62.38.24:8091"


def metrics(rows):
    lines = []
    for engine, steps, accepted in rows:
        labels = f'engine="{engine}",model_name="glm"'
        for name, value in (("num_drafts", steps), ("num_draft_tokens", steps * 3),
                            ("num_accepted_tokens", accepted)):
            lines.append(f"vllm:spec_decode_{name}_total{{{labels}}} {value}.0")
        for pos in range(3):
            value = accepted if pos == 0 else 0
            lines.append(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{pos}"}} {value}.0')
    return "\n".join(lines)


def parsed(rows):
    return native.parse_mtp_metrics_text(metrics(rows), 3)


def combined(rows, url=URL0):
    return pd.aggregate_mtp_snapshots([parsed(rows)], urls=[url], num_speculative_tokens=3)


class MTPMetricsTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            "A5_BENCH_PD_PREFILL_TOKENIZE_URL": "http://141.62.38.12:8090",
            "A5_BENCH_PD_DECODE_METRICS_URL": f"{URL0},{URL1}",
            "A5_BENCH_PD_MTP_METRICS_URL": URL0,
            "A5_BENCH_PD_EXPECTED_D_ENGINE_COUNT": "2",
            "A5_BENCH_PD_PREFILL_DP_SIZE": "1",
            "A5_BENCH_PD_DECODE_DP_SIZE": "2",
        }
        self.config = SimpleNamespace(base_url="http://141.62.38.24:1999", data_parallel_size=2)

    def summarize(self, before, after, expected=2):
        return pd.summarize_pd_mtp_acceptance(before, after, num_speculative_tokens=3,
                                              expected_dp_size=expected)

    def test_actual_user_metrics_counted_once(self):
        snap = combined([("0", 4670, 39), ("1", 4400, 21)])
        self.assertEqual(snap["draft_steps"], 9070)
        self.assertEqual(snap["draft_tokens"], 27210)
        self.assertEqual(snap["accepted_tokens"], 60)
        self.assertEqual(snap["accepted_tokens_per_position"], [60, 0, 0])
        self.assertEqual(snap["engine_label_values"], ["0", "1"])

    def test_shared_source_selection_keeps_both_route_endpoints(self):
        cfg = pd._read_pd_config(self.env, self.config)
        self.assertEqual(cfg["decode_metrics_urls"], (URL0, URL1))
        self.assertEqual(cfg["mtp_metrics_urls"], (URL0,))
        contract = {"version": 1, "policy": "explicit-endpoint-rank", "backend_rank_headers": False,
                    "prefill": [{"rank": 0, "endpoint": "141.62.38.12:8090", "available": True}],
                    "decode": [{"rank": i, "endpoint": f"141.62.38.24:{8090+i}", "available": True}
                               for i in range(2)]}
        validate_proxy_contract(contract, 2, prefill_url=cfg["prefill_tokenize_url"],
                                decode_urls=cfg["decode_metrics_urls"])
        pd.validate_pd_mode_config(self.config, cfg, mode="round-robin")
        with mock.patch.object(native, "fetch_mtp_metrics_snapshot", return_value=parsed([("0", 4670, 39), ("1", 4400, 21)])) as fetch:
            snap = pd.fetch_pd_mtp_metrics_snapshot(cfg["mtp_metrics_urls"], num_speculative_tokens=3)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.args, (URL0,))
        self.assertEqual(snap["draft_steps"], 9070)

    def test_batch_one_deltas_and_percent_unchanged(self):
        before = combined([("0", 1500, 12), ("1", 1459, 11)])
        after = combined([("0", 2500, 17), ("1", 2498, 15)])
        result = self.summarize(before, after)
        self.assertEqual(result["draft_steps"], 2039)
        self.assertEqual(result["draft_tokens"], 6117)
        self.assertEqual(result["accepted_draft_tokens"], 9)
        self.assertAlmostEqual(result["mtp_acceptance_rate_pct"], 0.14713094654242276)
        self.assertTrue(result["engine_coverage_verified"])
        self.assertEqual(result["engine_label_values"], ["0", "1"])
        self.assertEqual(pd.format_mtp_acceptance(result), "MTP_accept=0.147131%")

    def test_batch_two_deltas(self):
        result = self.summarize(combined([("0", 2502, 17), ("1", 2500, 15)]),
                                combined([("0", 4670, 39), ("1", 4400, 21)]))
        self.assertEqual((result["draft_steps"], result["draft_tokens"], result["accepted_draft_tokens"]),
                         (4068, 12204, 28))
        self.assertAlmostEqual(result["mtp_acceptance_rate_pct"], 0.22943297279580466)

    def test_unconfigured_shared_sources_rejected(self):
        del self.env["A5_BENCH_PD_MTP_METRICS_URL"]
        cfg = pd._read_pd_config(self.env, self.config)
        snap = parsed([("0", 4670, 39), ("1", 4400, 21)])
        result = pd.fetch_pd_mtp_metrics_snapshot(cfg["mtp_metrics_urls"], num_speculative_tokens=3,
                                                 fetch_snapshot=lambda *a, **k: snap)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("A5_BENCH_PD_MTP_METRICS_URL", result["reason"])
        self.assertNotIn("draft_steps", result)

    def test_overlap_rejected_even_if_scrapes_differ(self):
        result = pd.aggregate_mtp_snapshots([parsed([("0", 100, 1)]), parsed([("0", 102, 2)])],
                                           urls=[URL0, URL1], num_speculative_tokens=3)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["overlapping_engines"], ["0"])

    def test_disjoint_sources_sum_without_namespacing(self):
        result = pd.aggregate_mtp_snapshots([parsed([("0", 4670, 39)]), parsed([("1", 4400, 21)])],
                                           urls=[URL0, URL1], num_speculative_tokens=3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["draft_steps"], 9070)
        self.assertEqual(result["engine_label_values"], ["0", "1"])

    def test_equal_values_on_distinct_engines_are_not_deduplicated(self):
        result = pd.aggregate_mtp_snapshots([parsed([("0", 100, 1)]), parsed([("1", 100, 1)])],
                                           urls=[URL0, URL1], num_speculative_tokens=3)
        self.assertEqual(result["draft_steps"], 200)

    def test_partial_source_failure_is_unavailable(self):
        result = pd.aggregate_mtp_snapshots([parsed([("0", 100, 1)]), {"status": "unavailable", "reason": "timeout"}],
                                           urls=[URL0, URL1], num_speculative_tokens=3)
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("timeout", result["reason"])

    def test_missing_engine_labels_rejected(self):
        snap = parsed([("0", 100, 1)])
        snap["engine_label_values"] = []
        result = pd.aggregate_mtp_snapshots([snap], urls=[URL0], num_speculative_tokens=3)
        self.assertEqual(result["status"], "unavailable")

    def test_coverage_must_be_exact(self):
        for rows in ([("0", 100, 1)], [("0", 100, 1), ("1", 100, 1), ("2", 100, 1)]):
            with self.subTest(rows=rows):
                snap = combined(rows)
                result = self.summarize(snap, snap)
                self.assertEqual(result["status"], "unavailable")
                self.assertFalse(result["engine_coverage_verified"])

    def test_eight_engine_global_exporter_supported(self):
        before = combined([(str(i), 100, 1) for i in range(8)])
        after = combined([(str(i), 200, 2) for i in range(8)])
        result = self.summarize(before, after, expected=8)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["draft_steps"], 800)
        self.assertTrue(result["engine_coverage_verified"])

    def test_source_change_rejected(self):
        before = combined([("0", 100, 1), ("1", 100, 1)])
        after = combined([("0", 200, 2), ("1", 200, 2)], url=URL1)
        self.assertEqual(self.summarize(before, after)["status"], "unavailable")

    def test_engine_identity_change_rejected(self):
        before = combined([("0", 100, 1), ("1", 100, 1)])
        after = combined([("0", 200, 2), ("2", 200, 2)])
        self.assertEqual(self.summarize(before, after)["status"], "unavailable")

    def test_counter_reset_remains_unavailable(self):
        before = combined([("0", 200, 2), ("1", 200, 2)])
        after = combined([("0", 100, 1), ("1", 100, 1)])
        self.assertEqual(self.summarize(before, after)["status"], "unavailable")

    def test_missing_positions_rejected(self):
        snap = combined([("0", 100, 1), ("1", 100, 1)])
        after = copy.deepcopy(snap)
        after["positions_seen"] = [0]
        self.assertEqual(self.summarize(snap, after)["status"], "unavailable")

    def test_source_must_be_a_configured_D_endpoint(self):
        for value in ("http://141.62.38.12:8090", f"{URL0},{URL0}", URL0 + "/metrics"):
            with self.subTest(value=value), self.assertRaises(pd.PDNativeAPCError):
                pd._read_pd_config(dict(self.env, A5_BENCH_PD_MTP_METRICS_URL=value), self.config)

    def test_empty_sources_and_missing_snapshots(self):
        self.assertEqual(pd.fetch_pd_mtp_metrics_snapshot([], num_speculative_tokens=3)["status"], "unavailable")
        result = pd.aggregate_mtp_snapshots([parsed([("0", 100, 1)])], urls=[URL0, URL1], num_speculative_tokens=3)
        self.assertEqual(result["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
