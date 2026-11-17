import unittest
from pd_barrier.metrics import summarize
from pd_barrier.protocol import make_manifest


def trace(dp=2, bs=2, low=False):
    manifest = make_manifest("test", dp, bs, 8, 6)
    events = []
    for rank in range(dp):
        counts = {rid: 0 for rid, r in manifest["requests"].items() if r == rank}
        seq = 0
        for step in range(6):
            selections = [list(counts)] if not low else [[rid] for rid in counts]
            for ids in selections:
                seq += 1
                for rid in ids:
                    counts[rid] += 1
                events.append(
                    dict(
                        event="D_DECODE_STEP",
                        decode_rank=rank,
                        step_seq=seq,
                        source_timestamp_monotonic_ns=seq * 10000000,
                        host_clock_domain="host",
                        batch_size=len(ids),
                        counts={r: counts[r] for r in ids},
                        deltas={r: 1 for r in ids},
                    )
                )
    return manifest, events


class MetricsTests(unittest.TestCase):
    def test_full_batch(self):
        m, e = trace()
        r = summarize(m, e, 0)
        self.assertEqual(r["batch_status"], "TARGET_MET")
        self.assertAlmostEqual(r["global_decode_tps"], 400)
        self.assertEqual(
            r["per_rank"]["0"]["tpot_observation_normalized_ms"]["p99"], 10
        )

    def test_small_batch_retains_metrics(self):
        m, e = trace(low=True)
        r = summarize(m, e, 0)
        self.assertEqual(r["batch_status"], "TARGET_NOT_MET")
        self.assertGreater(r["global_decode_tps"], 0)
        self.assertFalse(r["per_rank"]["0"]["batch_target_met"])
        self.assertTrue(r["warnings"])

    def test_missing_step_unavailable(self):
        m, e = trace()
        del e[2]
        r = summarize(m, e)
        self.assertIsNone(r["global_decode_tps"])
        self.assertEqual(r["per_rank"]["0"]["status"], "UNAVAILABLE")

    def test_cross_host_no_false_global_alignment(self):
        m, e = trace()
        for row in e:
            row["host_clock_domain"] = str(row["decode_rank"])
        r = summarize(m, e)
        self.assertIsNone(r["global_decode_tps"])
        self.assertEqual(r["per_rank"]["0"]["window_scope"], "rank-local")

    def test_mtp_uses_committed_token_deltas(self):
        m, e = trace()
        m["output_tokens"] = 12
        for row in e:
            row["counts"] = {k: v * 2 for k, v in row["counts"].items()}
            row["deltas"] = {k: v * 2 for k, v in row["deltas"].items()}
        r = summarize(m, e, 0)
        self.assertEqual(r["per_rank"]["0"]["tpot_observation_normalized_ms"]["p99"], 5)
        self.assertAlmostEqual(r["global_decode_tps"], 800)
        self.assertIsNone(r["mtp_acceptance"])

    def test_bad_totals_not_reported_as_perf(self):
        m, e = trace()
        e[-1]["counts"][next(iter(e[-1]["counts"]))] = 100
        self.assertIsNone(summarize(m, e)["global_decode_tps"])

    def test_empty(self):
        m, e = trace()
        self.assertEqual(summarize(m, [])["batch_status"], "UNAVAILABLE")

    def test_window_excludes_startup_batch(self):
        m, e = trace(low=True)
        # Startup remains split, later observations combine both requests.
        result = []
        for rank in range(2):
            rows = [r for r in e if r["decode_rank"] == rank]
            result.extend(rows[:2])
            for i in range(2, len(rows), 2):
                a, b = rows[i : i + 2]
                result.append(
                    dict(
                        a,
                        step_seq=i // 2 + 2,
                        batch_size=2,
                        counts={**a["counts"], **b["counts"]},
                        deltas={**a["deltas"], **b["deltas"]},
                    )
                )
        r = summarize(m, result, 0.2)
        self.assertEqual(r["batch_status"], "TARGET_MET")


if __name__ == "__main__":
    unittest.main()


class OutputHookTests(unittest.TestCase):
    def test_real_mixin_counts_committed_tokens_after_free(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from barrier_fakes import Base, FakeScheduler, Bridge, request, Status

        epoch = {
            "manifest": make_manifest("hook", 1, 1, 8192, 2),
            "status": "PREPARING",
        }
        bridge = Bridge(0, epoch)
        scheduler = FakeScheduler(bridge)
        rid = next(iter(epoch["manifest"]["requests"]))
        req = request(epoch, rid)
        scheduler.add_request(req)
        scheduler.schedule()
        scheduler.finished_recving_kv_req_ids.add(req.request_id)
        scheduler.schedule()
        bridge.epoch["status"] = "RELEASED"
        output = scheduler.schedule()

        def consume(self, out, model):
            req.output_token_ids.extend([1, 2])
            req.status = Status.FINISHED_STOPPED
            self._free_request(req)
            self.assert_idle_during_update = bridge.idle
            return "upstream-result"

        with patch.object(Base, "update_from_output", consume, create=True):
            self.assertEqual(
                scheduler.update_from_output(output, SimpleNamespace()),
                "upstream-result",
            )
        self.assertFalse(scheduler.assert_idle_during_update)
        self.assertTrue(bridge.idle)
        self.assertEqual(bridge.events[-1]["event"], "DECODE_STEP")
        self.assertEqual(bridge.events[-1]["deltas"], {rid: 2})

    def test_final_telemetry_after_complete_is_kept_and_retry_deduplicated(self):
        from pd_barrier.protocol import Coordinator
        from barrier_fakes import CAPACITY

        c = Coordinator(1)
        c.hello(0, "i", CAPACITY)
        m = make_manifest("final", 1, 1, 8192, 2)
        c.create(m)
        rid = next(iter(m["requests"]))
        c.on_event(0, dict(event="RESERVED", epoch_id="final"))
        c.on_event(0, dict(event="KV_READY", epoch_id="final", request_id=rid))
        c.release("final")
        for kind in ("FIRST_SCHEDULED", "FINISHED"):
            c.on_event(
                0, dict(event=kind, epoch_id="final", request_id=rid, batch_size=1)
            )
        row = dict(
            event="DECODE_STEP",
            epoch_id="final",
            step_seq=1,
            counts={rid: 2},
            deltas={rid: 2},
            batch_size=1,
            timestamp_monotonic_ns=10,
            clock_domain="test",
        )
        c.on_event(0, row)
        c.on_event(0, row)
        self.assertEqual(sum(e["event"] == "D_DECODE_STEP" for e in c.events), 1)
