import copy
import unittest
from pd_barrier.protocol import (
    BarrierError,
    Coordinator,
    capacity_required,
    make_manifest,
)
from pd_barrier.runner import validate_trace
from barrier_fakes import CAPACITY


class ProtocolTests(unittest.TestCase):
    def setup_epoch(self, dp=2, bs=2):
        self.now = 1.0
        c = Coordinator(dp, clock=lambda: self.now)
        for r in range(dp):
            c.hello(r, str(r), CAPACITY)
        m = make_manifest("epoch1", dp, bs, 8192, 128)
        c.create(m)
        return c, m

    def arm(self, c):
        for r in range(c.dp):
            c.on_event(r, dict(event="RESERVED", epoch_id="epoch1"))

    def ready(self, c, m):
        for rid, rank in m["requests"].items():
            c.on_event(
                rank,
                dict(
                    event="KV_READY",
                    epoch_id="epoch1",
                    request_id=rid,
                    clock_domain=str(rank),
                    timestamp_monotonic_ns=100,
                ),
            )

    def test_dp8_and_dp16_exact_one_to_one(self):
        for dp in (8, 16):
            c, m = self.setup_epoch(dp, 4)
            self.arm(c)
            for r in range(dp):
                self.assertEqual(list(m["requests"].values()).count(r), 4)
            self.ready(c, m)
            c.release("epoch1")
            for kind in ("FIRST_SCHEDULED", "FINISHED"):
                for rid, rank in m["requests"].items():
                    c.on_event(
                        rank,
                        dict(
                            event=kind,
                            epoch_id="epoch1",
                            request_id=rid,
                            batch_size=4,
                            clock_domain=str(rank),
                            timestamp_monotonic_ns=200,
                        ),
                    )
            self.assertEqual(c.epoch["status"], "COMPLETE")
            self.assertTrue(
                validate_trace(c.snapshot(), c.events)["all_kv_ready_before_release"]
            )

    def test_partial_readiness_and_duplicate_event_cannot_release(self):
        c, m = self.setup_epoch()
        self.arm(c)
        rid = next(iter(m["requests"]))
        row = dict(event="KV_READY", epoch_id="epoch1", request_id=rid)
        for _ in range(10):
            c.on_event(0, row)
        self.assertEqual(len(c.epoch["ready"]), 1)
        with self.assertRaises(BarrierError):
            c.release("epoch1")

    def test_stale_release(self):
        c, m = self.setup_epoch()
        self.arm(c)
        self.ready(c, m)
        with self.assertRaises(BarrierError):
            c.release("old")
        self.assertEqual(c.epoch["status"], "READY")

    def test_wrong_rank_aborts(self):
        c, m = self.setup_epoch()
        self.arm(c)
        with self.assertRaises(BarrierError):
            c.on_event(
                1,
                dict(
                    event="KV_READY",
                    epoch_id="epoch1",
                    request_id=next(iter(m["requests"])),
                ),
            )
        self.assertEqual(c.epoch["status"], "ABORTED")

    def test_early_decode_aborts(self):
        c, m = self.setup_epoch()
        self.arm(c)
        with self.assertRaises(BarrierError):
            c.on_event(
                0,
                dict(
                    event="FIRST_SCHEDULED",
                    epoch_id="epoch1",
                    request_id=next(iter(m["requests"])),
                ),
            )
        self.assertEqual(c.epoch["status"], "ABORTED")

    def test_rank_crash_heartbeat_does_not_resurrect(self):
        c, _ = self.setup_epoch()
        self.now += 11
        c.heartbeat(0, "0", [])
        self.assertEqual(c.epoch["reason"], "RANK_HEARTBEAT_EXPIRED")

    def test_epoch_timeout(self):
        c, _ = self.setup_epoch()
        self.now += 601
        c.tick()
        self.assertEqual(c.epoch["reason"], "EPOCH_TIMEOUT")

    def test_duplicate_rank_process_rejected(self):
        c, _ = self.setup_epoch()
        with self.assertRaises(BarrierError):
            c.hello(0, "other-process", CAPACITY)
        self.assertEqual(c.epoch["status"], "ABORTED")

    def test_capacity_insufficient_before_epoch_exists(self):
        c = Coordinator(1)
        c.hello(0, "0", dict(CAPACITY, free_blocks=1))
        with self.assertRaisesRegex(BarrierError, "CAPACITY_INSUFFICIENT"):
            c.create(make_manifest("e", 1, 4, 131072, 1024))
        self.assertIsNone(c.epoch)

    def test_capacity_includes_all_groups_output_and_mtp(self):
        m = make_manifest("e", 1, 4, 8192, 1024)
        need = capacity_required(m, CAPACITY)
        self.assertGreater(need, 4 * 2 * ((8192 + 1024) // 128))
        for changes in (
            {"max_num_seqs": 1},
            {"max_model_len": 8192},
            {"token_budget": 1},
        ):
            with self.assertRaises(BarrierError):
                capacity_required(m, dict(CAPACITY, **changes))

    def test_abort_idempotent_and_waits_for_drain(self):
        c, m = self.setup_epoch()
        c.abort("cancel")
        c.abort("another")
        self.assertEqual(c.epoch["reason"], "cancel")
        with self.assertRaises(BarrierError):
            c.create(make_manifest("epoch2", 2, 1, 8192, 128))
        for r in range(2):
            c.on_event(r, dict(event="DRAINED", epoch_id="epoch1"))
        c.create(make_manifest("epoch2", 2, 1, 8192, 128))
        self.assertEqual(c.epoch["status"], "RESERVING")

    def test_manifest_tampering_and_invalid_inputs(self):
        c, m = self.setup_epoch()
        for value in (0, -1, True):
            with self.assertRaises(BarrierError):
                make_manifest("e", value, 1, 1, 1)
        bad = copy.deepcopy(m)
        bad["requests"].clear()
        with self.assertRaises(BarrierError):
            c.create(bad)

    def test_finished_before_start_aborts(self):
        c, m = self.setup_epoch()
        self.arm(c)
        self.ready(c, m)
        c.release("epoch1")
        c.on_event(
            0,
            dict(
                event="FINISHED",
                epoch_id="epoch1",
                request_id=next(iter(m["requests"])),
            ),
        )
        self.assertEqual(c.epoch["status"], "ABORTED")

    def test_reuse_epoch_id_forbidden(self):
        c, m = self.setup_epoch()
        c.abort("x")
        for r in range(2):
            c.on_event(r, dict(event="DRAINED", epoch_id="epoch1"))
        with self.assertRaises(BarrierError):
            c.create(m)
