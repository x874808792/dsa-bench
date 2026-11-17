"""vLLM scheduler mixin, isolated for CPU contract tests.

Keep requests in WAITING_FOR_REMOTE_KVS with the connector's finished-receive
marker intact until release. Upstream cleanup then distinguishes completed and
in-flight DMA correctly; never free in-flight receive blocks ourselves.
"""

from __future__ import annotations

from .protocol import BarrierError, TERMINAL, capacity_required


class BarrierMixin:
    def _barrier_init(self, bridge, capacity, status_type):
        self._barrier = bridge
        self._barrier_capacity = capacity
        self._barrier_status = status_type
        self._barrier_requests = {}  # engine id -> stable logical id
        self._barrier_seen = set()
        self._barrier_ready = set()
        self._barrier_started = set()
        self._barrier_epoch = None
        self._barrier_failed = False
        self._metric_seq = 0
        self._metric_updating = False

    def _manifest(self):
        epoch, error = self._barrier.read()
        if error:
            raise BarrierError(error)
        if not epoch or epoch["status"] not in {"PREPARING", "READY", "RELEASED"}:
            raise BarrierError("no armed epoch")
        return epoch

    def add_request(self, request):
        # An installed barrier scheduler is deliberately exclusive. Normal
        # load-balance services use the original scheduler without this mixin.
        try:
            epoch = self._manifest()
            manifest = epoch["manifest"]
            meta = (request.kv_transfer_params or {}).get("benchmark_barrier", {})
            rid = meta.get("request_id")
            if (
                meta.get("epoch_id") != manifest["epoch_id"]
                or manifest["requests"].get(rid) != self._barrier.rank
            ):
                raise BarrierError("unknown epoch/request or wrong D rank")
            if epoch["status"] != "PREPARING":
                raise BarrierError("late request after preparation")
            if request.num_prompt_tokens != manifest["input_tokens"]:
                raise BarrierError("prompt token count differs from manifest")
            if request.sampling_params.max_tokens != manifest["output_tokens"]:
                raise BarrierError("output token count differs from manifest")
            if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
                raise BarrierError("remote prefill required")
            if self._barrier_epoch != manifest["epoch_id"]:
                if self.requests:
                    raise BarrierError("previous requests still resident")
                capacity = dict(
                    self._barrier_capacity,
                    free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                )
                if "kvaf_rank" in capacity:
                    from .kvaf_support import refresh

                    refresh(capacity)
                capacity_required(manifest, capacity)
                self._barrier_epoch = manifest["epoch_id"]
                self._barrier_requests.clear()
                self._barrier_seen.clear()
                self._barrier_ready.clear()
                self._barrier_started.clear()
                self._metric_seq = 0
                self._barrier_failed = False
            if rid in self._barrier_seen or request.request_id in self.requests:
                raise BarrierError("duplicate request; retries are forbidden")
            self._barrier_seen.add(rid)
            self._barrier_requests[request.request_id] = rid
            self._barrier.set_idle(False, 0)
        except BarrierError as exc:
            self._barrier.fail(str(exc))
            # Enqueue then use upstream finish path so EngineCore returns an
            # aborted output instead of crashing its process on bad input.
            if request.request_id not in self.requests:
                super().add_request(request)
            super().finish_requests(
                request.request_id, self._barrier_status.FINISHED_ABORTED
            )
            return
        super().add_request(request)

    def _try_promote_blocked_waiting_request(self, request):
        rid = self._barrier_requests.get(request.request_id)
        if rid is None:
            return super()._try_promote_blocked_waiting_request(request)
        epoch, error = self._barrier.read()
        if error or not epoch or epoch["status"] in TERMINAL:
            return False
        if request.request_id in self.failed_recving_kv_req_ids:
            self._barrier.fail("REMOTE_KV_RECEIVE_FAILED")
            return False
        if request.status == self._barrier_status.WAITING_FOR_REMOTE_KVS:
            if request.request_id not in self.finished_recving_kv_req_ids:
                return False
            # finished_recving is the full-request connector completion
            # contract. Partial layers/chunks must never generate this event.
            if request.num_computed_tokens < request.num_prompt_tokens - 1:
                self._barrier.fail("REMOTE_KV_INCOMPLETE: would require D prefill")
                return False
            if rid not in self._barrier_ready:
                self._barrier_ready.add(rid)
                self._barrier.emit(
                    "KV_READY", epoch_id=self._barrier_epoch, request_id=rid
                )
            if epoch["status"] != "RELEASED":
                return False
        return super()._try_promote_blocked_waiting_request(request)

    def schedule(self, *args, **kwargs):
        epoch, error = self._barrier.read()
        active_ids = [i for i in self._barrier_requests if i in self.requests]
        abort = error or (epoch and epoch["status"] == "ABORTED")
        if active_ids and abort:
            self._barrier_failed = True
            super().finish_requests(active_ids, self._barrier_status.FINISHED_ABORTED)
        output = super().schedule(*args, **kwargs)
        scheduled = set(output.num_scheduled_tokens) & self._barrier_requests.keys()
        preempted = (
            set(getattr(output, "preempted_req_ids", None) or ())
            & self._barrier_requests.keys()
        )
        if preempted or any(
            getattr(self.requests[i], "num_preemptions", 0)
            for i in self._barrier_requests
            if i in self.requests
        ):
            self._barrier.fail("PREEMPTION_INVALIDATES_RESERVED_EPOCH")
            raise RuntimeError(
                "reserved barrier request was preempted; restart D service"
            )
        if scheduled:
            epoch, error = self._barrier.read()
            if error or not epoch or epoch["status"] != "RELEASED":
                # A local APC/synchronous connector path bypassed remote wait.
                # Raise before EngineCore can dispatch this SchedulerOutput.
                self._barrier.fail(
                    "UNSUPPORTED_PATH: model work before barrier release"
                )
                raise RuntimeError(
                    "PD barrier blocked unguarded model execution; restart D service"
                )
            first = scheduled - self._barrier_started
            for engine_id in sorted(first):
                rid = self._barrier_requests[engine_id]
                if rid not in self._barrier_ready:
                    self._barrier.fail("REQUEST_NOT_KV_READY")
                    raise RuntimeError("request scheduled without full remote KV")
                self._barrier_started.add(engine_id)
                self._barrier.emit(
                    "FIRST_SCHEDULED",
                    epoch_id=self._barrier_epoch,
                    request_id=rid,
                    batch_size=len(scheduled),
                )
        self._barrier_update_idle()
        return output

    def update_from_output(
        self, scheduler_output, model_runner_output, *args, **kwargs
    ):
        # Keep references: upstream may remove finished requests from its map.
        refs = {
            key: (self.requests[key], len(self.requests[key].output_token_ids))
            for key in scheduler_output.num_scheduled_tokens
            if key in self.requests and key in self._barrier_started
        }
        self._metric_updating = True
        self._metric_mtp = {}
        try:
            result = super().update_from_output(
                scheduler_output, model_runner_output, *args, **kwargs
            )
            if refs:
                self._metric_seq += 1
                counts = {
                    self._barrier_requests[key]: len(req.output_token_ids)
                    for key, (req, before) in refs.items()
                }
                deltas = {
                    self._barrier_requests[key]: len(req.output_token_ids) - before
                    for key, (req, before) in refs.items()
                }
                self._barrier.emit(
                    "DECODE_STEP",
                    epoch_id=self._barrier_epoch,
                    step_seq=self._metric_seq,
                    batch_size=len(refs),
                    counts=counts,
                    deltas=deltas,
                    mtp_stats=self._metric_mtp,
                )
            return result
        finally:
            self._metric_updating = False
            self._barrier_update_idle()

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats,
        num_draft_tokens,
        num_accepted_tokens,
        num_invalid_spec_tokens,
        request_id,
    ):
        # Observe the upstream verifier counters, including grammar-invalid
        # draft correction. Do not infer acceptance from output token counts.
        if self._metric_updating and request_id in self._barrier_started:
            rid = self._barrier_requests[request_id]
            proposed = num_draft_tokens - (num_invalid_spec_tokens or {}).get(
                request_id, 0
            )
            previous = self._metric_mtp.setdefault(rid, {"draft": 0, "accepted": 0})
            previous["draft"] += proposed
            previous["accepted"] += num_accepted_tokens
        return super().make_spec_decoding_stats(
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_invalid_spec_tokens,
            request_id,
        )

    def _free_request(self, request, *args, **kwargs):
        rid = self._barrier_requests.get(request.request_id)
        result = super()._free_request(request, *args, **kwargs)
        if rid is not None:
            epoch, error = self._barrier.read()
            if (
                not error
                and epoch
                and epoch["status"] == "RELEASED"
                and request.status != self._barrier_status.FINISHED_ABORTED
                and len(request.output_token_ids) == epoch["manifest"]["output_tokens"]
            ):
                self._barrier.emit(
                    "FINISHED", epoch_id=self._barrier_epoch, request_id=rid
                )
            elif not epoch or epoch["status"] not in TERMINAL:
                self._barrier.fail("REQUEST_FAILED_CANCELLED_OR_SHORT_OUTPUT")
        self._barrier_update_idle()
        return result

    def _free_blocks(self, request):
        result = super()._free_blocks(request)
        if hasattr(self, "_barrier"):
            self._barrier_update_idle()
        return result

    def _drain_deferred_frees(self):
        result = super()._drain_deferred_frees()
        if hasattr(self, "_barrier"):
            self._barrier_update_idle()
        return result

    def _barrier_update_idle(self):
        # Upstream retains cancelled requests with in-flight DMA in requests.
        # DRAINED is emitted only after those delayed frees have completed.
        self._barrier.set_idle(
            not self.requests and not self.deferred_frees and not self._metric_updating,
            self.kv_cache_manager.block_pool.get_num_free_blocks(),
        )
