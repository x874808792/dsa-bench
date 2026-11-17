import unittest
from barrier_fakes import Bridge, FakeScheduler, Status, request
from pd_barrier.protocol import make_manifest


class GateTests(unittest.TestCase):
    def setUp(self):
        self.epoch = {
            "manifest": make_manifest("e", 2, 2, 8192, 128),
            "status": "PREPARING",
        }
        self.bridge = Bridge(0, self.epoch)
        self.s = FakeScheduler(self.bridge)
        self.ids = [
            rid for rid, rank in self.epoch["manifest"]["requests"].items() if rank == 0
        ]
        self.reqs = [request(self.epoch, rid) for rid in self.ids]

    def prepare(self):
        for r in self.reqs:
            self.s.add_request(r)
        self.s.schedule()
        self.s.finished_recving_kv_req_ids.update(r.request_id for r in self.reqs)

    def test_upstream_promotion_is_withheld_until_release(self):
        self.prepare()
        for _ in range(4):
            self.assertEqual(self.s.schedule().num_scheduled_tokens, {})
        self.assertEqual(
            [e["event"] for e in self.bridge.events], ["KV_READY", "KV_READY"]
        )
        self.assertEqual(len(self.s.finished_recving_kv_req_ids), 2)
        self.assertEqual(self.s.freed, [])
        self.bridge.epoch["status"] = "RELEASED"
        output = self.s.schedule()
        self.assertEqual(len(output.num_scheduled_tokens), 2)
        self.assertEqual(len(self.s.finished_recving_kv_req_ids), 0)
        self.assertTrue(all(r.status == Status.RUNNING for r in self.reqs))
        self.assertTrue(
            all(r.num_computed_tokens == r.num_prompt_tokens - 1 for r in self.reqs)
        )

    def test_layer_partial_completion_is_not_full_ready(self):
        for r in self.reqs:
            self.s.add_request(r)
        self.s.schedule()  # blocks allocated, but no full-request completion
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {})
        self.assertFalse(self.bridge.events)

    def test_failed_receive_never_ready(self):
        self.prepare()
        self.s.failed_recving_kv_req_ids.add(self.reqs[0].request_id)
        self.s.schedule()
        self.assertIn("REMOTE_KV_RECEIVE_FAILED", self.bridge.error)
        self.assertNotIn(self.ids[0], self.s._barrier_ready)

    def test_short_kv_fails_instead_of_d_prefill(self):
        self.prepare()
        self.reqs[0].num_computed_tokens -= 128
        self.s.schedule()
        self.assertIn("REMOTE_KV_INCOMPLETE", self.bridge.error)

    def test_lease_loss_aborts_and_frees_completed_receive(self):
        self.prepare()
        self.s.schedule()
        self.bridge.error = "COORDINATOR_LEASE_EXPIRED"
        self.s.schedule()
        self.assertFalse(self.s.requests)
        self.assertEqual(len(self.s.freed), 2)

    def test_inflight_dma_is_not_freed_on_abort(self):
        for r in self.reqs:
            self.s.add_request(r)
        self.s.schedule()
        self.bridge.epoch["status"] = "ABORTED"
        self.s.schedule()
        self.assertEqual(self.s.freed, [])
        self.assertFalse(self.bridge.idle)
        # Simulated connector completion invokes upstream delayed-free path.
        for r in self.reqs:
            self.s._free_blocks(r)
        self.assertTrue(self.bridge.idle)

    def test_wrong_rank_aborts(self):
        r = request(self.epoch, "e-D1-R0")
        self.s.add_request(r)
        self.assertIn("wrong D rank", self.bridge.error)
        self.assertFalse(self.s.requests)

    def test_duplicate_logical_id_rejected(self):
        self.s.add_request(self.reqs[0])
        self.s.add_request(request(self.epoch, self.ids[0], "other-engine-id"))
        self.assertIn("duplicate", self.bridge.error)

    def test_missing_metadata_rejected(self):
        self.reqs[0].kv_transfer_params = None
        self.s.add_request(self.reqs[0])
        self.assertIsNotNone(self.bridge.error)

    def test_output_length_mismatch_rejected(self):
        self.reqs[0].sampling_params.max_tokens = 1
        self.s.add_request(self.reqs[0])
        self.assertIn("output token", self.bridge.error)

    def test_prompt_length_mismatch_rejected(self):
        self.reqs[0].num_prompt_tokens -= 1
        self.s.add_request(self.reqs[0])
        self.assertIn("prompt token", self.bridge.error)

    def test_small_first_batch_keeps_model_dispatch(self):
        self.s.add_request(self.reqs[0])
        self.s.schedule()
        self.s.finished_recving_kv_req_ids.add(self.reqs[0].request_id)
        self.s.schedule()
        self.bridge.epoch["status"] = "RELEASED"
        output = self.s.schedule()
        self.assertEqual(len(output.num_scheduled_tokens), 1)
        self.assertIsNone(self.bridge.error)

    def test_unexpected_local_hit_refuses_model_dispatch(self):
        self.s.add_request(self.reqs[0])
        self.reqs[0].status = Status.RUNNING
        with self.assertRaisesRegex(RuntimeError, "unguarded"):
            self.s.schedule()

    def test_short_output_aborts_epoch(self):
        self.prepare()
        self.s.schedule()
        self.bridge.epoch["status"] = "RELEASED"
        self.s.schedule()
        r = self.reqs[0]
        r.status = Status.FINISHED_STOPPED
        r.output_token_ids = [1]
        self.s._free_request(r)
        self.assertIn("SHORT_OUTPUT", self.bridge.error)

    def test_normal_finish_and_deferred_drain(self):
        self.prepare()
        self.s.schedule()
        self.bridge.epoch["status"] = "RELEASED"
        self.s.schedule()
        self.s.deferred_frees.append("fake-DMA-fence")
        for r in self.reqs:
            r.status = Status.FINISHED_STOPPED
            r.output_token_ids = [1] * 128
            self.s._free_request(r)
        self.assertFalse(self.bridge.idle)
        self.s._drain_deferred_frees()
        self.assertTrue(self.bridge.idle)
        self.assertEqual(sum(e["event"] == "FINISHED" for e in self.bridge.events), 2)

    def test_preemption_invalidates_epoch(self):
        self.prepare()
        self.s.schedule()
        self.bridge.epoch["status"] = "RELEASED"
        self.reqs[0].num_preemptions = 1
        with self.assertRaisesRegex(RuntimeError, "preempted"):
            self.s.schedule()
