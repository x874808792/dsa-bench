import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pd_barrier.reporting import render_report, client_latency_summary
from pd_barrier.metrics import mtp_summary, summarize
from pd_barrier.protocol import make_manifest, Coordinator
from barrier_fakes import Base, Bridge, FakeScheduler, CAPACITY, request


class ReportingTests(unittest.TestCase):
    def test_client_stats_are_request_weighted_and_keep_zero(self):
        rows = [
            dict(client_e2e_ms=100, client_ttft_ms=0),
            dict(client_e2e_ms=300, client_ttft_ms=None),
        ]
        result = client_latency_summary(rows)
        self.assertEqual(result["client_e2e_ms"]["mean"], 200)
        self.assertEqual(result["client_e2e_ms"]["p95"], 290)
        self.assertEqual(result["client_ttft_ms"]["count"], 1)
        self.assertEqual(result["client_ttft_ms"]["mean"], 0)

    def test_all_metrics_shown_with_no_telemetry(self):
        text = render_report({"status": "FAILED"})
        for field in ("E2E", "TTFT", "TPOT", "TPS", "MTP", "KV 传输时间", "N/A"):
            self.assertIn(field, text)
        self.assertNotIn("0.00%", text)

    def test_low_batch_retains_numbers(self):
        report = dict(
            status="PASSED",
            performance_status="AVAILABLE",
            performance=dict(
                batch_status="TARGET_NOT_MET",
                global_decode_tps=42,
                per_rank={
                    "0": dict(
                        decode_tps=42,
                        target_batch_step_fraction=0.5,
                        tpot_observation_normalized_ms=dict(mean=20),
                    )
                },
            ),
        )
        text = render_report(report)
        for value in ("42.000", "20.000", "50.00%", "性能数据保留"):
            self.assertIn(value, text)

    def test_mtp_missing_zero_and_invalid(self):
        self.assertIsNone(mtp_summary([dict(counts={"r": 1})])["acceptance"])
        self.assertIsNone(
            mtp_summary([dict(counts={"r": 1}, mtp_stats={})])["acceptance"]
        )
        row = dict(counts={"r": 1}, mtp_stats={"r": dict(draft=2, accepted=3)})
        self.assertIsNone(mtp_summary([row])["acceptance"])
        row["mtp_stats"]["r"]["accepted"] = 0
        self.assertEqual(mtp_summary([row])["acceptance"], 0)

    def test_mtp_aggregate_is_token_weighted(self):
        m = make_manifest("mtp", 2, 1, 8, 5)
        events = []
        for rank in range(2):
            rid = next(k for k, r in m["requests"].items() if r == rank)
            for seq in range(1, 6):
                events.append(
                    dict(
                        event="D_DECODE_STEP",
                        decode_rank=rank,
                        step_seq=seq,
                        source_timestamp_monotonic_ns=seq * 10000000,
                        host_clock_domain="h",
                        batch_size=1,
                        counts={rid: seq},
                        deltas={rid: 1},
                        mtp_stats={rid: dict(draft=1 if rank == 0 else 3, accepted=1)},
                    )
                )
        p = summarize(m, events, 0)
        self.assertEqual(p["mtp_acceptance"], 0.5)
        self.assertEqual(p["mtp_draft_tokens"], 16)
        self.assertEqual(p["mtp_accepted_tokens"], 8)

    def test_upstream_hook_corrects_invalid_and_preserves_result(self):
        m = make_manifest("hook", 1, 1, 8192, 128)
        bridge = Bridge(0, dict(manifest=m, status="PREPARING"))
        s = FakeScheduler(bridge)
        rid = next(iter(m["requests"]))
        req = request(bridge.epoch, rid)
        s.add_request(req)
        s.schedule()
        s.finished_recving_kv_req_ids.add(req.request_id)
        s.schedule()
        bridge.epoch["status"] = "RELEASED"
        out = s.schedule()
        sentinel = object()

        def consume(self, *args):
            self.make_spec_decoding_stats(
                None, 3, 1, {req.request_id: 1}, req.request_id
            )
            req.output_token_ids.extend([2, 3])
            return sentinel

        with (
            patch.object(Base, "update_from_output", consume, create=True),
            patch.object(
                Base, "make_spec_decoding_stats", return_value=sentinel, create=True
            ) as upstream,
        ):
            self.assertIs(s.update_from_output(out, SimpleNamespace()), sentinel)
            upstream.assert_called_once_with(
                None, 3, 1, {req.request_id: 1}, req.request_id
            )
        self.assertEqual(
            bridge.events[-1]["mtp_stats"], {rid: dict(draft=2, accepted=1)}
        )

    def test_coordinator_preserves_optional_mtp(self):
        c = Coordinator(1)
        c.hello(0, "test", CAPACITY)
        m = make_manifest("c", 1, 1, 8192, 128)
        c.create(m)
        rid = next(iter(m["requests"]))
        c.on_event(0, dict(event="RESERVED", epoch_id="c"))
        c.on_event(0, dict(event="KV_READY", epoch_id="c", request_id=rid))
        c.release("c")
        mtp = {rid: dict(draft=3, accepted=2)}
        row = dict(
            event="DECODE_STEP",
            epoch_id="c",
            step_seq=1,
            counts={rid: 3},
            deltas={rid: 3},
            mtp_stats=mtp,
            batch_size=1,
            timestamp_monotonic_ns=100,
            clock_domain="h",
        )
        c.on_event(0, row)
        c.on_event(0, row)
        self.assertEqual(c.events[-1]["mtp_stats"], mtp)
        self.assertEqual(sum(e["event"] == "D_DECODE_STEP" for e in c.events), 1)
