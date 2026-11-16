#!/usr/bin/env python3
"""Run the DSA+KVAF up-to-128Ki concurrent-performance and decode benchmark.

This is intentionally a small HTTP-only test. At each configured per-card
level (1/2/4/8/16 by default), it sends that many long prompts to *each* DP
rank in parallel. The prompt is up to 131,072 tokens, but is reduced from
``MAX_MODEL_LEN - output - MTP`` and rounded down to a chunk-prefill boundary.
Each request asks for the configured output-token count so the final prefill
dump is followed by sparse decode. ``/Card`` is the requested per-DP-rank
concurrency. During the run, the terminal is a one-second-refreshing status
page and complete raw observations are written under ``scripts/result``.

The client measures request-level TTFT and E2E from HTTP. Decode Batch, TPOT,
and TPS normally come only from the DP worker's real, full-graph pure-decode
steps: a level stays blank unless every DP rank reports an unpadded active-row
count equal to the requested ``/Card`` batch. Raw SSE arrival observations
remain in the JSON for diagnostics. A multi-node deployment without a shared
telemetry directory can explicitly opt into approximate client-SSE Decode
metrics; those values are visibly marked and never claim FULL-graph evidence.

By default this is a live-request capacity test, not a prefix-residency test.
``A5_BENCH_STAGED_PREFIX_WARMUP=true`` opts into a separate staged mode for a
server that supports vLLM's native prefix cache: every new stable prompt
variant is first warmed with one output token, then the full current level is
measured. The client requires the standard
``usage.prompt_tokens_details.cached_tokens`` telemetry in that mode, so a
server with prefix caching or prompt-token details disabled cannot accidentally
produce a misleading cache-hot result.

The service's own console log is the data-plane evidence. Each long request
must show the prefill plan, KVAF BatchPut/BatchGet, and LIDU access-table
markers emitted by the installed runtime.
BatchGet deliberately does not inspect its NPU mask for logging: doing so
would synchronize every layer. ``--profile-prefill`` and ``--profile-decode``
use the native NPU trace instead.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable


#MAX_BENCHMARK_PROMPT_TOKENS = 131_072
MAX_BENCHMARK_PROMPT_TOKENS = 524_288 
# Keep a deterministic, valid-token signature in nonzero prompt variants. The
# seed normally contains only about 10 tokens, while B12/B16 needs more than
# that many distinct contents per DP rank.
PROMPT_VARIANT_SIGNATURE_BITS = 16
DEFAULT_OUTPUT_TOKENS = 64
DEFAULT_PROFILE_DECODE_STEPS = 8
PROFILE_DECODE_WARMUP_TOKENS = 8
PROFILE_PREFILL_OUTPUT_TOKENS = 1
DEFAULT_LEVELS = (1, 2, 4, 8, 16)
# Mirrors a5_dsa_common.sh. B12 may safely pad to the B16 capture, while the
# exact-B12 Prefix Cache profile explicitly adds row 12 in .env/self-check.
DEFAULT_CUDAGRAPH_CAPTURE_ROWS = (1, 2, 4, 8, 16)
DEFAULT_REQUEST_TIMEOUT_SECONDS = 3000
PREFIX_WARMUP_OUTPUT_TOKENS = 1
# A behavioral APC probe needs several complete blocks, but must be cheap
# enough to reject an unsupported service before any 128Ki prefill begins.
# This is a minimum: the actual probe must also exceed DSA's sparse activation
# threshold or the request takes the BYPASS path and never writes the catalog.
PREFIX_CACHE_CAPABILITY_PROMPT_TOKENS = 4_096
# Keep this client-side default aligned with a5_dsa_common.sh. load_config()
# reads the actual value from .env so a benchmark cannot accidentally probe a
# service with a different DSA eligibility threshold using a BYPASS request.
DEFAULT_DSA_SPARSE_ACTIVATION_TOKENS = 6_144
# DSA REMOTE_PREFILL replays exactly one canonical logical block before it
# enters normal MTP graph decode. Do not permit a larger telemetry gap here:
# accepting 512 cached-missing tokens could turn a mostly cold final prefill
# into a false staged cache hit.
PREFIX_CACHE_REMOTE_TAIL_TOKENS = 128
SERVICE_PROBE_TIMEOUT_SECONDS = 15
SERVICE_STARTUP_WAIT_SECONDS = 120
SERVICE_RETRY_INTERVAL_SECONDS = 2
# ``/tokenize`` prepares client-side prompt IDs only. It must never hold a
# capacity run for the long inference timeout when an API frontend is not
# responding.
TOKENIZE_TIMEOUT_SECONDS = 60
LIVE_REFRESH_SECONDS = 1.0
# A short-lived marker enables per-DP worker telemetry only while this
# benchmark is running. Normal serving neither writes telemetry files nor
# exposes client-SSE timing as a device metric.  A multi-node internal-DP
# service keeps its one HTTP frontend on Node 0, but its worker ranks live on
# more than one host.  ``A5_BENCH_DECODE_TELEMETRY_ROOT`` may therefore point
# at a directory mounted at the same absolute path on every host; the default
# remains the old local /tmp location for single-node runs.
DECODE_TELEMETRY_ROOT = Path(tempfile.gettempdir()) / "vllm-ascend-benchmark-decode"
DECODE_TELEMETRY_MARKER = DECODE_TELEMETRY_ROOT / "active.json"
DECODE_TELEMETRY_MARKER_TTL_SECONDS = 5.0
DECODE_TELEMETRY_ROOT_ENV = "A5_BENCH_DECODE_TELEMETRY_ROOT"
# This is intentionally an explicit, multi-node-only escape hatch.  It keeps
# a practical benchmark usable where a shared filesystem is unavailable, but
# must never turn HTTP delivery timing into a claim about worker FULL graphs.
APPROXIMATE_SSE_DECODE_METRICS_ENV = (
    "A5_BENCH_ALLOW_APPROXIMATE_SSE_DECODE_METRICS"
)
PREFIX_CACHE_VERIFICATION_ENV = "A5_BENCH_PREFIX_CACHE_VERIFICATION"
PREFIX_CACHE_VERIFICATION_REQUIRED = "required"
PREFIX_CACHE_VERIFICATION_BEST_EFFORT = "best_effort"


class TestError(RuntimeError):
    pass


@dataclass(frozen=True)
class ServiceConfig:
    base_url: str
    api_key: str
    model: str
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    mtp_tokens: int
    output_tokens: int
    data_parallel_size: int
    levels: tuple[int, ...]
    prompt_variant_stride: int
    repeat_prompt_per_card: bool
    request_timeout_seconds: int
    staged_prefix_warmup: bool = False
    # ``required`` preserves the in-tree DSA contract: prove native APC with
    # cached_tokens before the long run and reject an unverified measurement.
    # ``best_effort`` still sends the same DP-local long warmup, but permits a
    # baseline vLLM server that does not expose that DSA-specific SSE field.
    prefix_cache_verification: str = PREFIX_CACHE_VERIFICATION_REQUIRED
    # Logical 128-token KVAF catalog blocks automatically planned per DP rank
    # by the service from MAX_MODEL_LEN and MAX_NUM_SEQS. This is a report of
    # the strict generic service contract, not a user-sized client knob.
    prefix_catalog_capacity_blocks: int = 0
    # DSA admits a prompt to PREFILL only when its length is strictly greater
    # than this threshold. The staged APC capability probe derives its length
    # from it, rather than assuming a 4Ki prompt is cacheable.
    dsa_sparse_activation_tokens: int = DEFAULT_DSA_SPARSE_ACTIVATION_TOKENS
    # Request-row graph captures as configured for the same service process.
    cudagraph_capture_rows: tuple[int, ...] = DEFAULT_CUDAGRAPH_CAPTURE_ROWS
    # None preserves the legacy host-local /tmp telemetry path.  In a
    # multi-node internal-DP run this is an absolute shared-filesystem path,
    # supplied through A5_BENCH_DECODE_TELEMETRY_ROOT on every service host.
    decode_telemetry_root: Path | None = None
    # Deployment topology is client metadata. Node 0 retains the only HTTP
    # frontend; a benchmark may also run from a separate client host.
    node_count: int = 1
    # Explicitly permit client-SSE Decode timing when a multi-node service has
    # no shared worker-telemetry directory. This is an approximation only.
    allow_approximate_sse_decode_metrics: bool = False
    # Optional client-local JSONL workload. When configured, selected records
    # are tokenized once before the measurement and their token IDs, rather
    # than the synthetic rotating seed, are sent to the Completion endpoint.
    prompt_jsonl: Path | None = None
    prompt_jsonl_field: str = "question"
    # ``truncate`` preserves the benchmark's fixed chunk-aligned shape when a
    # source record is longer than that shape; ``strict`` rejects any length
    # mismatch. Short records are always rejected.
    prompt_dataset_length_policy: str = "truncate"

    @property
    def uses_approximate_sse_decode_metrics(self) -> bool:
        """Whether this run intentionally bypasses worker graph telemetry."""

        return (
            self.node_count > 1
            and self.decode_telemetry_root is None
            and self.allow_approximate_sse_decode_metrics
        )

    @property
    def uses_strict_prefix_cache_verification(self) -> bool:
        """Whether staged warmup must prove native APC through SSE telemetry."""

        return (
            self.staged_prefix_warmup
            and self.prefix_cache_verification
            == PREFIX_CACHE_VERIFICATION_REQUIRED
        )


def uses_repeated_prompt_content(config: ServiceConfig) -> bool:
    """Whether all requests on one DP rank use one long token prompt."""

    return config.repeat_prompt_per_card or config.prompt_jsonl is not None


@dataclass(frozen=True)
class PrefixCatalogCapacityRequirement:
    """Per-DP immutable catalog capacity needed by one staged client run."""

    long_prompt_tokens: int
    long_prompt_blocks: int
    long_prefix_count: int
    capability_probe_tokens: int
    capability_probe_blocks: int
    required_blocks: int


@dataclass(frozen=True)
class PromptSource:
    """Prevalidated prompt-token source used by all benchmark request phases.

    JSONL mode deliberately has one long prompt: every capacity request uses
    the same token IDs, while request IDs and DP routing remain independent.
    """

    seed: tuple[int, ...]
    marker: int
    dataset_prompt: tuple[int, ...] | None = None
    dataset_raw_token_count: int | None = None

    @property
    def uses_dataset(self) -> bool:
        return self.dataset_prompt is not None


@dataclass
class Result:
    case_id: str
    dp_rank: int
    status: str
    http_status: int
    error: str
    started_at: float
    ttft_ms: float | None
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    stream_token_events: list[tuple[float, int]]
    # ``None`` means the server did not expose vLLM's prompt-cache telemetry.
    # It is intentionally distinct from ``0`` (a measured cache miss).
    cached_tokens: int | None = None
    prefix_cache_telemetry_error: str = ""


@dataclass(frozen=True)
class PrefixWarmupRun:
    """One level's new, DP-local prompt variants warmed before measurement."""

    level: int
    new_prompt_variants: tuple[tuple[int, int], ...]
    results: list[Result]
    # A repeated-prompt capacity experiment has no new content after B1. Keep
    # that distinct from an ordinary pending or completed cold warmup so the
    # dashboard cannot make a deliberate skip look like a fast prefill.
    status: str = "ok"
    message: str = ""


@dataclass
class PrefixWarmupProgress:
    """Live state for one staged long-prefix warmup wave."""

    level: int
    new_prompt_variants: tuple[tuple[int, int], ...]
    results: list[Result] = field(default_factory=list)


@dataclass(frozen=True)
class PrefixCacheCapabilityProbe:
    """Per-DP same-prompt warm/replay evidence collected before capacity work."""

    prompt_tokens: int
    warm_results: list[Result]
    replay_results: list[Result]
    status: str = "completed"
    message: str = ""


@dataclass
class LiveRequest:
    """A client-observed request state safe to read while streaming."""

    case_id: str
    dp_rank: int
    status: str = "queued"
    started_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    emitted_tokens: int = 0
    stream_token_events: list[tuple[float, int]] = field(default_factory=list)
    # A stream callback after its terminal result is a transport-ordering
    # anomaly. Keep only bounded diagnostics for it: terminal request metrics
    # and the frozen approximate Decode result must remain immutable.
    late_stream_event_count: int = 0
    late_stream_token_ids: int = 0
    last_late_stream_at: float | None = None
    result: Result | None = None


class BenchmarkRunState:
    """Collect live request state and produce a JSON-safe benchmark snapshot.

    The table-facing Decode fields are set only from worker-published FULL
    graph telemetry. Client SSE observations are preserved separately for
    diagnosis, but cannot create a Decode TPOT/TPS result. The explicit
    multi-node SSE approximation is the sole exception: it publishes a live
    all-DP full-batch estimate once such a window exists, then freezes its
    final estimate after every capacity stream terminates.
    """

    _MISSING_DECODE_TELEMETRY = (
        "waiting for a pure-decode FULL graph replay with the requested "
        "unpadded active rows on every DP rank"
    )

    def __init__(self, config: ServiceConfig, revision: str) -> None:
        self._config = config
        self._revision = revision
        self._created_at = time.perf_counter()
        self._created_wall_time = time.time()
        self._lock = threading.Lock()
        self._active_level: int | None = None
        self._requests: dict[int, dict[tuple[str, int], LiveRequest]] = {
            level: {
                (f"L{level}-DP{dp_rank}-R{request_index}", dp_rank): LiveRequest(
                    case_id=f"L{level}-DP{dp_rank}-R{request_index}",
                    dp_rank=dp_rank,
                )
                for dp_rank in range(config.data_parallel_size)
                for request_index in range(1, level + 1)
            }
            for level in config.levels
        }
        self._scheduler_samples: dict[int, list[dict[str, float | None]]] = {
            level: [] for level in config.levels
        }
        self._decode_telemetry: dict[int, dict[str, Any] | None] = {
            level: None for level in config.levels
        }
        # SSE delivery is asynchronous with the remote DP workers. Never let
        # late terminal delivery change an already published capacity result.
        self._frozen_client_sse_decode: dict[int, dict[str, Any] | None] = {
            level: None for level in config.levels
        }
        self._prefix_warmups: dict[int, PrefixWarmupRun] = {}
        self._active_prefix_warmup: PrefixWarmupProgress | None = None
        self._prefix_cache_capability: PrefixCacheCapabilityProbe | None = None
        self._profiles: list[BenchmarkDecodeProfile] = []
        self._errors: list[str] = []

    def begin_level(self, level: int) -> None:
        with self._lock:
            self._active_level = level

    def request_started(self, level: int, case_id: str, dp_rank: int, at: float) -> None:
        with self._lock:
            request = self._requests[level][(case_id, dp_rank)]
            request.status = "running"
            request.started_at = at

    def observe_output(
        self,
        level: int,
        case_id: str,
        dp_rank: int,
        at: float,
        token_count: int,
    ) -> None:
        with self._lock:
            request = self._requests[level][(case_id, dp_rank)]
            if request.result is not None:
                # ``call_stream`` normally delivers every SSE event before its
                # terminal result. If a delayed callback arrives anyway, keep
                # a diagnostic count without rewriting terminal progress,
                # request timing, or the frozen table/summary metric.
                request.late_stream_event_count += 1
                request.late_stream_token_ids += token_count
                request.last_late_stream_at = at
                return
            request.status = "decode"
            request.first_token_at = request.first_token_at or at
            request.last_token_at = at
            request.emitted_tokens += token_count
            request.stream_token_events.append((at, token_count))

    def request_finished(self, level: int, result: Result) -> None:
        with self._lock:
            request = self._requests[level][(result.case_id, result.dp_rank)]
            request.status = result.status
            request.result = result
            if request.started_at is None:
                request.started_at = result.started_at
            if result.ttft_ms is not None and request.first_token_at is None:
                request.first_token_at = result.started_at + result.ttft_ms / 1000.0
            if result.stream_token_events:
                request.last_token_at = result.started_at + (
                    result.stream_token_events[-1][0] / 1000.0
                )
                request.emitted_tokens = sum(
                    token_count for _, token_count in result.stream_token_events
                )
                request.stream_token_events = [
                    (result.started_at + offset_ms / 1000.0, token_count)
                    for offset_ms, token_count in result.stream_token_events
                ]
            if (
                self._frozen_client_sse_decode[level] is None
                and all(
                    candidate.result is not None
                    for candidate in self._requests[level].values()
                )
            ):
                # ``call_stream`` invokes this for a terminal [DONE] or an
                # error outcome. In either case every request now has its
                # terminal stream record, so freeze the valid result or its
                # fail-closed reason exactly once.
                self._frozen_client_sse_decode[level] = (
                    self._client_decode_metrics_unlocked(
                        level, list(self._requests[level].values())
                    )
                )

    def observe_scheduler_metrics(
        self,
        level: int,
        metrics: tuple[float, float] | None,
    ) -> None:
        with self._lock:
            self._scheduler_samples[level].append(
                {
                    "elapsed_ms": (time.perf_counter() - self._created_at) * 1000.0,
                    "running": None if metrics is None else metrics[0],
                    "waiting": None if metrics is None else metrics[1],
                }
            )

    def set_decode_telemetry(self, level: int, telemetry: dict[str, Any]) -> None:
        """Publish worker-owned Decode fields for one requested capacity level."""

        with self._lock:
            self._decode_telemetry[level] = telemetry

    def set_profiles(self, profiles: list["BenchmarkDecodeProfile"]) -> None:
        with self._lock:
            self._profiles = list(profiles)

    def set_prefix_warmup(self, warmup: PrefixWarmupRun) -> None:
        """Expose completed staged warm-up work without counting it as capacity."""

        with self._lock:
            if (
                self._active_prefix_warmup is not None
                and self._active_prefix_warmup.level == warmup.level
            ):
                self._active_prefix_warmup = None
            self._prefix_warmups[warmup.level] = warmup

    def begin_prefix_warmup(
        self,
        level: int,
        new_prompt_variants: tuple[tuple[int, int], ...],
    ) -> None:
        """Publish a planned warmup before its long requests start streaming."""

        with self._lock:
            if self._active_prefix_warmup is not None:
                raise AssertionError(
                    "cannot begin a staged prefix warmup while another is active"
                )
            self._active_prefix_warmup = PrefixWarmupProgress(
                level=level,
                new_prompt_variants=new_prompt_variants,
            )

    def record_prefix_warmup_result(self, level: int, result: Result) -> None:
        """Record one completed cold/hit observation during a warmup wave."""

        with self._lock:
            warmup = self._active_prefix_warmup
            if warmup is None or warmup.level != level:
                raise AssertionError(
                    "received a staged prefix warmup result without its active wave"
                )
            warmup.results.append(result)

    def set_prefix_cache_capability(
        self,
        probe: PrefixCacheCapabilityProbe,
    ) -> None:
        """Persist staged-mode capability evidence before long warmup starts."""

        with self._lock:
            self._prefix_cache_capability = probe

    def add_error(self, error: str) -> None:
        with self._lock:
            self._errors.append(error)

    @staticmethod
    def _distribution(
        values: list[float], *, include_avg: bool = False
    ) -> dict[str, float | int] | None:
        if not values:
            return None
        distribution: dict[str, float | int] = {
            "count": len(values),
            "min": min(values),
            "p50": statistics.median(values),
            "p75": percentile(values, 0.75),
            "p90": percentile(values, 0.90),
            "p99": percentile(values, 0.99),
            "max": max(values),
        }
        # TPOT is the sole caller that opts into this. Keep the generic
        # distribution schema unchanged for request latency, Prefix Cache,
        # and other unrelated diagnostics.
        if include_avg:
            distribution["avg"] = statistics.fmean(values)
        return distribution

    def _client_decode_metrics_unlocked(
        self,
        level: int,
        requests: list[LiveRequest],
    ) -> dict[str, Any]:
        """Build a live, all-DP-full-batch SSE approximation.

        SSE arrival is frontend delivery timing, not a worker step clock. In
        particular, dividing all delivered IDs by a window that grows while
        some rows drain measures a tail-inclusive E2E rate, whereas TPOT still
        samples only short decode gaps. That produced contradictory B16 TPOT
        and TPS values. Publish only after the one interval in which every
        requested row on every DP is decoding exists; derive displayed TPS
        from the same per-request TPOT p50 (B * 1000 / TPOT). The caller
        freezes this exact calculation when all responses become terminal.
        """

        finalized = all(request.result is not None for request in requests)

        def unavailable(
            reason: str,
            *,
            per_dp: dict[str, dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            return {
                "source": "client_sse",
                "finalized": finalized,
                "batch": None,
                "tpot_ms": None,
                "tps": None,
                "per_dp": {} if per_dp is None else per_dp,
                "unavailable_reason": reason,
            }

        if any(
            request.result is not None and request.result.status != "ok"
            for request in requests
        ):
            return unavailable(
                "cannot form a client-SSE full-batch approximation because "
                "at least one capacity request failed"
            )
        if any(request.first_token_at is None for request in requests):
            return unavailable("waiting for every capacity request to enter decode")
        if any(request.last_token_at is None for request in requests):
            return unavailable("waiting for a decode timestamp from every request")
        if any(len(request.stream_token_events) < 2 for request in requests):
            return unavailable(
                "waiting for every capacity request's second SSE decode event"
            )

        # A Bn result means n decode rows *on every DP at once*, not merely
        # that each rank had its own Bn interval at some different time.
        # The common intersection explicitly rejects a staggered all-card
        # ramp or a reduced-batch tail.
        full_batch_start = max(
            request.first_token_at
            for request in requests
            if request.first_token_at is not None
        )
        full_batch_end = min(
            request.last_token_at
            for request in requests
            if request.last_token_at is not None
        )
        if full_batch_end <= full_batch_start:
            return unavailable(
                "no positive all-DP full-batch SSE window: at least one "
                "capacity row completed before every row entered decode"
            )

        all_tpot_ms: list[float] = []
        per_dp: dict[str, dict[str, Any]] = {}
        for dp_rank in range(self._config.data_parallel_size):
            rank_requests = [
                request for request in requests if request.dp_rank == dp_rank
            ]
            if len(rank_requests) != level:
                return unavailable(
                    f"DP{dp_rank} has {len(rank_requests)} requests; expected {level}",
                    per_dp=per_dp,
                )
            rank_tpot_ms: list[float] = []
            for request in rank_requests:
                for previous, current in zip(
                    request.stream_token_events,
                    request.stream_token_events[1:],
                ):
                    previous_at, _ = previous
                    current_at, token_count = current
                    if (
                        previous_at < full_batch_start
                        or current_at > full_batch_end
                        or token_count <= 0
                    ):
                        continue
                    elapsed_ms = (current_at - previous_at) * 1000.0
                    if elapsed_ms <= 0.0 or not math.isfinite(elapsed_ms):
                        continue
                    rank_tpot_ms.extend([elapsed_ms / token_count] * token_count)
            rank_tpot = self._distribution(rank_tpot_ms, include_avg=True)
            if rank_tpot is None:
                return unavailable(
                    f"DP{dp_rank} has no complete SSE token interval inside "
                    "the all-DP full-batch window",
                    per_dp=per_dp,
                )
            per_dp[str(dp_rank)] = {
                "batch": level,
                "window_start_after_run_ms": (
                    full_batch_start - self._created_at
                ) * 1000.0,
                "window_end_after_run_ms": (
                    full_batch_end - self._created_at
                ) * 1000.0,
                "sampled_token_ids": len(rank_tpot_ms),
                "tpot_ms": rank_tpot,
                "tps_from_tpot_p50": level * 1000.0 / float(rank_tpot["p50"]),
                "tps_from_tpot_avg": level * 1000.0 / float(rank_tpot["avg"]),
            }
            all_tpot_ms.extend(rank_tpot_ms)

        tpot_ms = self._distribution(all_tpot_ms, include_avg=True)
        if tpot_ms is None:
            return unavailable(
                "no full-batch client-SSE TPOT samples", per_dp=per_dp
            )
        per_card_tps = level * 1000.0 / float(tpot_ms["avg"])
        return {
            "source": "client_sse",
            "finalized": finalized,
            "batch": {
                "count": len(all_tpot_ms),
                "min": float(level),
                "p50": float(level),
                "max": float(level),
            },
            "tpot_ms": tpot_ms,
            # Client delivery cannot establish an independent physical-rate
            # counter. Keep its displayed approximation mathematically tied to
            # the displayed TPOT instead of silently mixing tail E2E time into
            # TPS: C = B * 1000 / TPOT_avg; G = C * DP. ``per_card_median``
            # is the established table schema key; for this SSE-only view it
            # intentionally carries that derived C value, not a median of the
            # per-DP diagnostic estimates.
            "tps": {
                "global": per_card_tps * self._config.data_parallel_size,
                "per_card_median": per_card_tps,
                # Use this exact displayed all-DP TPOT distribution so that
                # P99C is directly checkable as B / TPOT_p99.  Do not take
                # p99 of instantaneous TPS: inversion would report the
                # fastest one percent rather than the slow tail.
                "per_card_p99": level * 1000.0 / float(tpot_ms["p99"]),
            },
            "tps_basis": "requested_per_card * 1000 / tpot_ms.avg",
            "tps_p99_basis": (
                "requested_per_card * 1000 / all-DP token-weighted "
                "SSE-interval tpot_ms.p99"
            ),
            "per_dp": per_dp,
            "unavailable_reason": None,
        }

    def _approximate_sse_decode_telemetry(
        self,
        client_sse: dict[str, Any],
    ) -> dict[str, Any]:
        """Expose an explicitly non-authoritative Decode view from SSE.

        This path exists only for a multi-node deployment which cannot mount a
        common worker telemetry directory. Do not loosen the readiness check:
        all DP ranks must share one current full-batch window before the table
        can show a value. The final observation is frozen only after every
        request terminates. Even then, SSE is frontend delivery timing, not
        evidence that a FULL graph executed with the requested rows.
        """

        ready = (
            client_sse["batch"] is not None
            and client_sse["tpot_ms"] is not None
            and client_sse["tps"] is not None
        )
        return {
            "source": "client_sse_approximate",
            "approximate": True,
            "worker_graph_verified": False,
            "finalized": client_sse["finalized"],
            "batch": client_sse["batch"] if ready else None,
            "tpot_ms": client_sse["tpot_ms"] if ready else None,
            "tps": client_sse["tps"] if ready else None,
            "tps_basis": client_sse.get("tps_basis") if ready else None,
            "tps_p99_basis": client_sse.get("tps_p99_basis") if ready else None,
            "per_dp": client_sse["per_dp"],
            "observed_dp_ranks": (
                list(range(self._config.data_parallel_size)) if ready else []
            ),
            "unavailable_reason": (
                None if ready else client_sse["unavailable_reason"]
            ),
        }

    @staticmethod
    def _serialize_result(result: Result) -> dict[str, Any]:
        return {
            "status": result.status,
            "http_status": result.http_status,
            "error": result.error,
            "ttft_ms": result.ttft_ms,
            "total_ms": result.total_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cached_tokens": result.cached_tokens,
            "prefix_cache_telemetry_error": result.prefix_cache_telemetry_error,
            "stream_token_events": [
                {"offset_ms": offset_ms, "token_ids": token_count}
                for offset_ms, token_count in result.stream_token_events
            ],
        }

    @staticmethod
    def _prefix_warmup_counts(
        results: list[Result],
        *,
        telemetry_required: bool = True,
    ) -> dict[str, int]:
        """Classify completed warm requests without guessing from TTFT."""

        cold = 0
        hits = 0
        unknown = 0
        failed = 0
        for result in results:
            if result.status != "ok":
                failed += 1
                unknown += 1
            elif result.prefix_cache_telemetry_error:
                unknown += 1
            # With strict verification, the capability probe established that
            # this frontend reports a positive cached_tokens on a hit, so an
            # absent field means cold. Baseline best-effort mode intentionally
            # has no such proof: absence must remain unknown.
            elif result.cached_tokens is None:
                if telemetry_required:
                    cold += 1
                else:
                    unknown += 1
            elif result.cached_tokens == 0:
                cold += 1
            else:
                hits += 1
        return {
            "completed": len(results),
            "cold": cold,
            "hits": hits,
            "telemetry_missing": unknown,
            "failed": failed,
        }

    def _prefix_cache_snapshot_unlocked(
        self,
        requests: list[LiveRequest],
    ) -> dict[str, Any]:
        """Summarize only measurement requests' native APC telemetry.

        Prefix cache state belongs to the server and is local to a DP worker.
        The benchmark deliberately uses the server's ``cached_tokens`` field
        rather than inferring a hit from a lower TTFT.
        """

        if not self._config.staged_prefix_warmup:
            return {
                "mode": "disabled",
                "status": "disabled",
                "minimum_cached_tokens_for_hit": None,
                "measurement": {
                    "completed": 0,
                    "hits": 0,
                    "misses": 0,
                    "telemetry_missing": 0,
                    "cached_tokens": None,
                },
            }

        completed = [
            request.result for request in requests if request.result is not None
        ]
        strict_verification = self._config.uses_strict_prefix_cache_verification
        minimum_cached_tokens = (
            prefix_cache_min_cached_tokens(self._config)
            if strict_verification
            else None
        )
        if strict_verification:
            assert minimum_cached_tokens is not None
            hits = [
                result
                for result in completed
                if result.cached_tokens is not None
                and not result.prefix_cache_telemetry_error
                and result.cached_tokens >= minimum_cached_tokens
            ]
            misses = [
                result
                for result in completed
                if result.cached_tokens is not None
                and not result.prefix_cache_telemetry_error
                and result.cached_tokens < minimum_cached_tokens
            ]
        else:
            # A non-DSA frontend may expose a similarly named field with a
            # different cache unit/semantic. Keep it as raw diagnostics below,
            # but never turn it into a benchmark-declared hit or miss.
            hits = []
            misses = []
        telemetry_missing = [
            result
            for result in completed
            if result.cached_tokens is None or result.prefix_cache_telemetry_error
        ]
        cached_tokens = [
            float(result.cached_tokens)
            for result in completed
            if result.cached_tokens is not None
            and not result.prefix_cache_telemetry_error
        ]
        if not completed:
            status = "pending"
        elif not strict_verification:
            status = "unverified"
        elif telemetry_missing:
            status = "telemetry_missing"
        elif misses:
            status = "miss"
        elif len(completed) < len(requests):
            status = "partial"
        else:
            status = "hit"
        return {
            "mode": "staged_warmup",
            "status": status,
            "verification": self._config.prefix_cache_verification,
            "minimum_cached_tokens_for_hit": minimum_cached_tokens,
            "measurement": {
                "completed": len(completed),
                "hits": len(hits),
                "misses": len(misses),
                "telemetry_missing": len(telemetry_missing),
                "cached_tokens": self._distribution(cached_tokens),
            },
        }

    def _prefix_warmup_snapshot_unlocked(self, level: int) -> dict[str, Any]:
        if not self._config.staged_prefix_warmup:
            return {"enabled": False, "status": "disabled"}
        active = self._active_prefix_warmup
        if active is not None and active.level == level:
            status = "running"
            message = ""
            variants = active.new_prompt_variants
            results = active.results
        else:
            warmup = self._prefix_warmups.get(level)
            if warmup is None:
                return {
                    "enabled": True,
                    "status": "pending",
                    "message": "",
                    "output_tokens": PREFIX_WARMUP_OUTPUT_TOKENS,
                    "new_prompt_variants": [],
                    "progress": {
                        "planned": 0,
                        "completed": 0,
                        "cold": 0,
                        "hits": 0,
                        "telemetry_missing": 0,
                        "failed": 0,
                    },
                    "results": [],
                }
            status = warmup.status
            if status == "ok" and not all(
                result.status == "ok" for result in warmup.results
            ):
                status = "error"
            message = warmup.message
            variants = warmup.new_prompt_variants
            results = warmup.results
        counts = self._prefix_warmup_counts(
            results,
            telemetry_required=self._config.uses_strict_prefix_cache_verification,
        )
        return {
            "enabled": True,
            "status": status,
            "message": message,
            "output_tokens": PREFIX_WARMUP_OUTPUT_TOKENS,
            "new_prompt_variants": [
                {"dp_rank": dp_rank, "variant": variant}
                for dp_rank, variant in variants
            ],
            "progress": {
                "planned": len(variants),
                **counts,
            },
            "results": [
                {
                    "case_id": result.case_id,
                    "dp_rank": result.dp_rank,
                    **self._serialize_result(result),
                }
                for result in results
            ],
        }

    def _prefix_cache_capability_snapshot_unlocked(self) -> dict[str, Any]:
        if not self._config.staged_prefix_warmup:
            return {"enabled": False, "status": "disabled"}
        if not self._config.uses_strict_prefix_cache_verification:
            return {
                "enabled": True,
                "status": "unverified",
                "message": (
                    "best-effort staged warmup: no DSA cached_tokens "
                    "capability probe was requested"
                ),
            }
        probe = self._prefix_cache_capability
        if probe is None:
            return {"enabled": True, "status": "pending"}
        return {
            "enabled": True,
            "status": probe.status,
            "message": probe.message,
            "prompt_tokens": probe.prompt_tokens,
            "minimum_cached_tokens_for_hit": (
                prefix_cache_min_cached_tokens_for_prompt(probe.prompt_tokens)
            ),
            "warm_results": [
                {
                    "case_id": result.case_id,
                    "dp_rank": result.dp_rank,
                    **self._serialize_result(result),
                }
                for result in probe.warm_results
            ],
            "replay_results": [
                {
                    "case_id": result.case_id,
                    "dp_rank": result.dp_rank,
                    **self._serialize_result(result),
                }
                for result in probe.replay_results
            ],
        }

    def _level_snapshot_unlocked(self, level: int) -> dict[str, Any]:
        """Build one level's request, DP, and frontend-metrics diagnostics."""

        requests = list(self._requests[level].values())
        total = len(requests)
        finished = [request for request in requests if request.result is not None]
        succeeded = [request for request in finished if request.status == "ok"]
        ttfts = [
            (request.first_token_at - request.started_at) * 1000.0
            for request in requests
            if request.started_at is not None and request.first_token_at is not None
        ]
        e2es = [
            request.result.total_ms
            for request in succeeded
            if request.result is not None
        ]
        per_dp: dict[str, dict[str, int]] = {}
        for dp_rank in range(self._config.data_parallel_size):
            rank_requests = [
                request for request in requests if request.dp_rank == dp_rank
            ]
            rank_finished = [
                request for request in rank_requests if request.result is not None
            ]
            per_dp[str(dp_rank)] = {
                "scheduled": len(rank_requests),
                "submitted": sum(
                    request.started_at is not None for request in rank_requests
                ),
                "decode_observed": sum(
                    request.first_token_at is not None for request in rank_requests
                ),
                "completed": len(rank_finished),
                "ok": sum(request.status == "ok" for request in rank_finished),
                "emitted_token_ids": sum(
                    request.emitted_tokens for request in rank_requests
                ),
            }
        samples = self._scheduler_samples[level]
        running = [
            sample["running"] for sample in samples if sample["running"] is not None
        ]
        waiting = [
            sample["waiting"] for sample in samples if sample["waiting"] is not None
        ]
        # Normally never fall back to SSE timing for the table: an HTTP stream
        # can be buffered and staggered independently of a worker forward, so
        # it cannot establish that a full requested-row graph actually ran.
        # A specifically opted-in multi-node run without a shared telemetry
        # directory is the one visible approximation exception below.
        worker_decode_telemetry = self._decode_telemetry[level] or {
            "source": "worker_full_graph",
            "batch": None,
            "tpot_ms": None,
            "tps": None,
            "per_dp": {},
            "observed_dp_ranks": [],
            "unavailable_reason": self._MISSING_DECODE_TELEMETRY,
        }
        client_sse_decode_observation = self._frozen_client_sse_decode[level]
        if client_sse_decode_observation is None:
            client_sse_decode_observation = self._client_decode_metrics_unlocked(
                level, requests
            )
        decode_telemetry = (
            self._approximate_sse_decode_telemetry(client_sse_decode_observation)
            if self._config.uses_approximate_sse_decode_metrics
            else worker_decode_telemetry
        )
        return {
            "level": level,
            "requested_per_card": level,
            "global_requests": total,
            "progress": {
                "scheduled": total,
                "submitted": sum(request.started_at is not None for request in requests),
                "decode_observed": sum(
                    request.first_token_at is not None for request in requests
                ),
                "completed": len(finished),
                "ok": len(succeeded),
                "failed": len(finished) - len(succeeded),
            },
            "request_metrics_ms": {
                "ttft": self._distribution(ttfts),
                "e2e": self._distribution(e2es),
            },
            "decode_telemetry": decode_telemetry,
            # Kept for offline request-delivery diagnostics. For the explicit
            # multi-node bypass this is the one terminally frozen aggregate;
            # raw per-request SSE events (and any late-event counters) remain
            # below for diagnosis. Neither is worker-graph proof.
            "client_sse_decode_observation": client_sse_decode_observation,
            "prefix_cache": self._prefix_cache_snapshot_unlocked(requests),
            "prefix_warmup": self._prefix_warmup_snapshot_unlocked(level),
            "scheduler_metrics": {
                "source": "/metrics aggregated by the frontend; DP scope unspecified",
                "max_running": max(running) if running else None,
                "max_waiting": max(waiting) if waiting else None,
                "samples": samples,
            },
            "per_dp": per_dp,
            "requests": [
                {
                    "case_id": request.case_id,
                    "dp_rank": request.dp_rank,
                    "state": request.status,
                    "started_after_run_ms": (
                        None
                        if request.started_at is None
                        else (request.started_at - self._created_at) * 1000.0
                    ),
                    "first_token_after_run_ms": (
                        None
                        if request.first_token_at is None
                        else (request.first_token_at - self._created_at) * 1000.0
                    ),
                    "last_token_after_run_ms": (
                        None
                        if request.last_token_at is None
                        else (request.last_token_at - self._created_at) * 1000.0
                    ),
                    "emitted_token_ids": request.emitted_tokens,
                    "late_sse_after_terminal": {
                        "event_count": request.late_stream_event_count,
                        "token_ids": request.late_stream_token_ids,
                        "last_after_run_ms": (
                            None
                            if request.last_late_stream_at is None
                            else (
                                request.last_late_stream_at - self._created_at
                            )
                            * 1000.0
                        ),
                    },
                    "result": (
                        None
                        if request.result is None
                        else self._serialize_result(request.result)
                    ),
                }
                for request in sorted(
                    requests, key=lambda request: (request.dp_rank, request.case_id)
                )
            ],
        }

    def snapshot(self, *, final: bool = False) -> dict[str, Any]:
        with self._lock:
            elapsed_ms = (time.perf_counter() - self._created_at) * 1000.0
            return {
                "schema_version": 1,
                "status": "final" if final else "running",
                "created_at_unix_s": self._created_wall_time,
                "generated_at_unix_s": time.time(),
                "elapsed_ms": elapsed_ms,
                "revision": self._revision,
                "config": {
                    "base_url": self._config.base_url,
                    "model": self._config.model,
                    "max_model_len": self._config.max_model_len,
                    "max_num_batched_tokens": self._config.max_num_batched_tokens,
                    "max_num_seqs": self._config.max_num_seqs,
                    "mtp_tokens": self._config.mtp_tokens,
                    "output_tokens": self._config.output_tokens,
                    "data_parallel_size": self._config.data_parallel_size,
                    "node_count": self._config.node_count,
                    "decode_telemetry_root": (
                        None
                        if self._config.decode_telemetry_root is None
                        else str(self._config.decode_telemetry_root)
                    ),
                    "allow_approximate_sse_decode_metrics": (
                        self._config.allow_approximate_sse_decode_metrics
                    ),
                    "uses_approximate_sse_decode_metrics": (
                        self._config.uses_approximate_sse_decode_metrics
                    ),
                    "levels": list(self._config.levels),
                    "prompt_variant_stride": self._config.prompt_variant_stride,
                    "repeat_prompt_per_card": self._config.repeat_prompt_per_card,
                    "effective_repeated_prompt_content": (
                        uses_repeated_prompt_content(self._config)
                    ),
                    "prompt_source": (
                        "jsonl" if self._config.prompt_jsonl is not None else "synthetic"
                    ),
                    "prompt_jsonl": (
                        None
                        if self._config.prompt_jsonl is None
                        else str(self._config.prompt_jsonl)
                    ),
                    "prompt_jsonl_field": self._config.prompt_jsonl_field,
                    "prompt_dataset_length_policy": (
                        self._config.prompt_dataset_length_policy
                    ),
                    "staged_prefix_warmup": self._config.staged_prefix_warmup,
                    "prefix_cache_verification": (
                        self._config.prefix_cache_verification
                    ),
                    "prefix_catalog_capacity_blocks": (
                        self._config.prefix_catalog_capacity_blocks
                    ),
                    "dsa_sparse_activation_tokens": (
                        self._config.dsa_sparse_activation_tokens
                    ),
                    "prefix_cache_capability_prompt_tokens": (
                        prefix_cache_capability_prompt_tokens(self._config)
                        if self._config.uses_strict_prefix_cache_verification
                        else None
                    ),
                    "prompt_tokens": benchmark_prompt_tokens(self._config),
                    "max_prompt_tokens": MAX_BENCHMARK_PROMPT_TOKENS,
                    "prompt_alignment_tokens": self._config.max_num_batched_tokens,
                },
                "active_level": self._active_level,
                "prefix_cache_capability": (
                    self._prefix_cache_capability_snapshot_unlocked()
                ),
                "levels": [
                    self._level_snapshot_unlocked(level) for level in self._config.levels
                ],
                "capacity_diagnostics": {
                    "kv_pool_capacity": None,
                    "kv_pool_capacity_unavailable_reason": (
                        "The serving API does not expose resident/indexer KV pool "
                        "capacity or per-DP allocation snapshots. Consult the service "
                        "startup capacity report for those values."
                    ),
                    "available_client_observations": (
                        "Per-level /metrics maxima and per-DP request progression are "
                        "stored above."
                    ),
                },
                "profiles": [
                    {
                        "level": profile.level,
                        "steps": profile.steps,
                        "status": profile.status,
                        "message": profile.message,
                        "started_at_unix_s": profile.started_at,
                        "trace_dirs": [str(path) for path in profile.trace_dirs],
                        "kernel_evidence": [
                            {"path": str(path), "records": records}
                            for path, records in profile.kernel_evidence
                        ],
                    }
                    for profile in self._profiles
                ],
                "errors": list(self._errors),
            }


class BenchmarkResultWriter:
    """Persist an atomically-updated live snapshot and an immutable final one."""

    def __init__(self) -> None:
        result_root = Path(__file__).resolve().parent / "result"
        timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        candidate = result_root / f"benchmark-{timestamp}"
        suffix = 1
        while candidate.exists():
            candidate = result_root / f"benchmark-{timestamp}-{suffix:02d}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=False)
        self.run_dir = candidate
        self.live_path = self.run_dir / "live.json"
        self.summary_path = self.run_dir / "summary.json"

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        temporary_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)

    def write_live(self, snapshot: dict[str, Any]) -> None:
        self._write_json(self.live_path, snapshot)

    def write_final(self, snapshot: dict[str, Any]) -> None:
        self._write_json(self.summary_path, snapshot)


class BenchmarkDecodeTelemetry:
    """Read qualifying FULL-graph decode steps published by DP workers.

    A marker in ``/tmp`` enables the recorder only during a benchmark run.
    The worker emits an event only after a pure uniform-decode ACLGraph replay
    has produced sampled output IDs. This reader additionally requires the
    worker's *unpadded active rows* to equal the requested ``/Card`` level and
    requires evidence from every DP rank. Reduced tails, padded graph buckets,
    eager forwards, and client SSE delivery are therefore unable to create a
    table value.
    """

    def __init__(self, config: ServiceConfig) -> None:
        self._config = config
        self.run_id = uuid.uuid4().hex
        self._baselines: dict[int, dict[int, tuple[str, int]]] = {}
        self._root = config.decode_telemetry_root or DECODE_TELEMETRY_ROOT
        self._marker_path = (
            self._root / "active.json"
            if config.decode_telemetry_root is not None
            else DECODE_TELEMETRY_MARKER
        )

    @staticmethod
    def _unavailable(
        reason: str,
        *,
        per_dp: dict[str, dict[str, Any]] | None = None,
        observed_dp_ranks: list[int] | None = None,
    ) -> dict[str, Any]:
        return {
            "source": "worker_full_graph",
            "batch": None,
            "tpot_ms": None,
            "tps": None,
            "per_dp": {} if per_dp is None else per_dp,
            "observed_dp_ranks": (
                [] if observed_dp_ranks is None else observed_dp_ranks
            ),
            "unavailable_reason": reason,
        }

    def _refresh_marker(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        BenchmarkResultWriter._write_json(
            self._marker_path,
            {
                "schema_version": 2,
                "run_id": self.run_id,
                "expires_at_unix_s": time.time()
                + DECODE_TELEMETRY_MARKER_TTL_SECONDS,
            },
        )

    def _read_dp(self, dp_rank: int) -> dict[str, Any] | None:
        try:
            payload = json.loads(
                (self._root / f"dp-{dp_rank}.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict) or payload.get("run_id") != self.run_id:
            return None
        if not isinstance(payload.get("session_id"), str):
            return None
        if not isinstance(payload.get("decode_steps"), list):
            return None
        return payload

    def _valid_steps(
        self,
        payload: dict[str, Any],
        after_sequence: int,
    ) -> list[dict[str, float | int | bool]]:
        """Normalize only worker-side pure FULL-graph replay observations."""

        steps: list[dict[str, float | int | bool]] = []
        expected_query_len = self._config.mtp_tokens + 1
        for raw_step in payload["decode_steps"]:
            if not isinstance(raw_step, dict):
                continue
            try:
                sequence = int(raw_step["sequence"])
                active_rows = int(raw_step["active_rows"])
                graph_rows = int(raw_step["graph_rows"])
                step_ms = float(raw_step["step_ms"])
                token_ids = int(raw_step["token_ids"])
                query_len = int(raw_step["query_len"])
                started_at_unix_s = float(raw_step["started_at_unix_s"])
                finished_at_unix_s = float(raw_step["finished_at_unix_s"])
            except (KeyError, TypeError, ValueError):
                continue
            pure_decode = raw_step.get("pure_decode") is True
            graph_replay = raw_step.get("graph_replay") is True
            if (
                sequence > after_sequence
                and active_rows > 0
                and graph_rows >= active_rows
                and step_ms > 0.0
                and math.isfinite(step_ms)
                and token_ids > 0
                and query_len == expected_query_len
                and math.isfinite(started_at_unix_s)
                and math.isfinite(finished_at_unix_s)
                and finished_at_unix_s > started_at_unix_s
                and pure_decode
                and graph_replay
            ):
                steps.append(
                    {
                        "sequence": sequence,
                        "active_rows": active_rows,
                        "graph_rows": graph_rows,
                        "step_ms": step_ms,
                        "token_ids": token_ids,
                        "query_len": query_len,
                        "started_at_unix_s": started_at_unix_s,
                        "finished_at_unix_s": finished_at_unix_s,
                        "pure_decode": True,
                        "graph_replay": True,
                    }
                )
        return steps

    def _common_full_graph_steps(
        self,
        steps_by_rank: dict[int, list[dict[str, float | int | bool]]],
    ) -> tuple[
        dict[int, list[dict[str, float | int | bool]]],
        list[tuple[float, float]],
    ] | None:
        """Return every full graph step that participates in a DP overlap.

        The old implementation retained only the newest overlapping forward
        from each DP.  That made the TPOT "distribution" consist of at most
        one step per card, often with each value duplicated only for accepted
        token IDs.  Build atomic wall-clock windows instead, then retain all
        worker steps that cover at least one window shared by every DP.

        This preserves the strict full-batch guarantee: a retained step has a
        positive-duration interval during which every DP rank also ran the
        requested unpadded FULL graph.  It merely avoids discarding the rest
        of the qualifying decode window.
        """

        boundaries = sorted(
            {
                float(step["started_at_unix_s"])
                for rank_steps in steps_by_rank.values()
                for step in rank_steps
            }
            | {
                float(step["finished_at_unix_s"])
                for rank_steps in steps_by_rank.values()
                for step in rank_steps
            }
        )
        selected_by_rank: dict[
            int, dict[int, dict[str, float | int | bool]]
        ] = {
            dp_rank: {} for dp_rank in range(self._config.data_parallel_size)
        }
        common_windows: list[tuple[float, float]] = []
        for window_start, window_end in zip(boundaries, boundaries[1:]):
            if window_end <= window_start:
                continue
            selected: dict[int, dict[str, float | int | bool]] = {}
            for dp_rank in range(self._config.data_parallel_size):
                covering = [
                    step
                    for step in steps_by_rank[dp_rank]
                    if float(step["started_at_unix_s"]) <= window_start
                    and window_end <= float(step["finished_at_unix_s"])
                ]
                if not covering:
                    break
                selected[dp_rank] = max(
                    covering,
                    key=lambda step: (
                        int(step["sequence"]),
                        float(step["finished_at_unix_s"]),
                    ),
                )
            if len(selected) != self._config.data_parallel_size:
                continue
            common_windows.append((window_start, window_end))
            for dp_rank, step in selected.items():
                selected_by_rank[dp_rank][int(step["sequence"])] = step

        if not common_windows:
            return None
        return (
            {
                dp_rank: sorted(
                    selected_by_rank[dp_rank].values(),
                    key=lambda step: int(step["sequence"]),
                )
                for dp_rank in range(self._config.data_parallel_size)
            },
            common_windows,
        )

    def begin_level(self, level: int) -> None:
        """Start a new level and exclude worker events from an earlier one."""

        self._refresh_marker()
        baselines: dict[int, tuple[str, int]] = {}
        for dp_rank in range(self._config.data_parallel_size):
            payload = self._read_dp(dp_rank)
            if payload is None:
                baselines[dp_rank] = ("", 0)
                continue
            try:
                baselines[dp_rank] = (
                    payload["session_id"], int(payload.get("last_sequence", 0))
                )
            except (TypeError, ValueError):
                baselines[dp_rank] = ("", 0)
        self._baselines[level] = baselines

    def sample(self, level: int) -> dict[str, Any]:
        """Return metrics only after every rank saw an exact active-row replay."""

        self._refresh_marker()
        baselines = self._baselines.get(level)
        if baselines is None:
            return self._unavailable("decode telemetry level has not been initialized")

        per_dp: dict[str, dict[str, Any]] = {}
        steps_by_rank: dict[int, list[dict[str, float | int | bool]]] = {}
        observed_ranks: list[int] = []
        for dp_rank in range(self._config.data_parallel_size):
            payload = self._read_dp(dp_rank)
            if payload is None:
                continue
            baseline_session, baseline_sequence = baselines[dp_rank]
            if payload["session_id"] != baseline_session:
                baseline_sequence = 0
            qualifying_steps = [
                step
                for step in self._valid_steps(payload, baseline_sequence)
                if int(step["active_rows"]) == level
            ]
            if not qualifying_steps:
                continue

            rank_token_ids = sum(
                int(step["token_ids"]) for step in qualifying_steps
            )
            rank_step_ms = sum(
                float(step["step_ms"]) for step in qualifying_steps
            )
            observed_ranks.append(dp_rank)
            steps_by_rank[dp_rank] = qualifying_steps
            per_dp[str(dp_rank)] = {
                "steps": len(qualifying_steps),
                "active_rows": sum(
                    int(step["active_rows"]) for step in qualifying_steps
                ),
                "token_ids": rank_token_ids,
                "step_ms": rank_step_ms,
                "mean_step_ms": rank_step_ms / len(qualifying_steps),
                "events": qualifying_steps,
            }

        missing_ranks = [
            dp_rank
            for dp_rank in range(self._config.data_parallel_size)
            if dp_rank not in steps_by_rank
        ]
        if missing_ranks:
            return self._unavailable(
                "waiting for a pure-decode FULL graph replay with "
                f"active_rows={level} on DP"
                + ", DP".join(str(dp_rank) for dp_rank in missing_ranks)
                + "; reduced rows, eager steps, and padded-only evidence are excluded",
                per_dp=per_dp,
                observed_dp_ranks=observed_ranks,
            )

        common_steps = self._common_full_graph_steps(steps_by_rank)
        if common_steps is None:
            return self._unavailable(
                "qualifying exact-row worker events exist on every DP, but "
                "there is no positive-duration common FULL-graph overlap "
                "cohort across all DP ranks",
                per_dp=per_dp,
                observed_dp_ranks=observed_ranks,
            )
        selected_steps_by_rank, common_windows = common_steps
        all_steps = [
            step
            for dp_rank in range(self._config.data_parallel_size)
            for step in selected_steps_by_rank[dp_rank]
        ]
        all_tpot_samples = [
            (
                float(step["step_ms"])
                * int(step["active_rows"])
                / int(step["token_ids"])
            )
            for step in all_steps
            for _ in range(int(step["token_ids"]))
        ]
        rank_tps_values: list[float] = []
        for dp_rank, rank_steps in selected_steps_by_rank.items():
            rank_token_ids = sum(int(step["token_ids"]) for step in rank_steps)
            rank_step_ms = sum(float(step["step_ms"]) for step in rank_steps)
            # The worker reports total accepted IDs across the concurrent
            # rows. Convert the full-step duration to a per-request TPOT so
            # that ``active_rows * 1000 / TPOT == card TPS``. Do not multiply
            # TPS itself by rows: it already counts every accepted ID.
            rank_tpot_samples = [
                float(step["step_ms"])
                * int(step["active_rows"])
                / int(step["token_ids"])
                for step in rank_steps
                for _ in range(int(step["token_ids"]))
            ]
            rank_tps = rank_token_ids * 1000.0 / rank_step_ms
            rank_tpot = BenchmarkRunState._distribution(
                rank_tpot_samples, include_avg=True
            )
            assert rank_tpot is not None
            rank_tps_values.append(rank_tps)
            per_dp[str(dp_rank)].update(
                {
                    "cohort_steps": len(rank_steps),
                    "cohort_token_ids": rank_token_ids,
                    "cohort_step_ms": rank_step_ms,
                    "cohort_tpot_ms": rank_tpot,
                    "cohort_tps": rank_tps,
                    "cohort_sequences": [
                        int(step["sequence"]) for step in rank_steps
                    ],
                }
            )
        tpot_ms = BenchmarkRunState._distribution(
            all_tpot_samples, include_avg=True
        )
        assert tpot_ms is not None
        return {
            "source": "worker_full_graph",
            "batch": {
                "count": len(all_steps),
                "min": min(float(step["active_rows"]) for step in all_steps),
                "p50": statistics.median(
                    float(step["active_rows"]) for step in all_steps
                ),
                "max": max(float(step["active_rows"]) for step in all_steps),
            },
            "tpot_ms": tpot_ms,
            "tps": {
                # DP ranks run their forwards in parallel. Global throughput
                # is therefore the sum of per-rank rates, not tokens divided
                # by the sum of independent rank wall times.
                "global": sum(rank_tps_values),
                "per_card_median": statistics.median(rank_tps_values),
                # Keep P99C tied directly to the displayed TPOT p99.  A p99
                # of instantaneous TPS would instead be the fastest tail.
                "per_card_p99": level * 1000.0 / float(tpot_ms["p99"]),
            },
            "tps_p99_basis": (
                "active_rows * 1000 / all-DP token-weighted cohort "
                "tpot_ms.p99"
            ),
            "per_dp": per_dp,
            "observed_dp_ranks": observed_ranks,
            "cohort": {
                "window_count": len(common_windows),
                "start_unix_s": common_windows[0][0],
                "end_unix_s": common_windows[-1][1],
                "duration_ms": sum(
                    (window_end - window_start) * 1000.0
                    for window_start, window_end in common_windows
                ),
                "per_dp_sequences": {
                    str(dp_rank): [
                        int(step["sequence"])
                        for step in selected_steps_by_rank[dp_rank]
                    ]
                    for dp_rank in range(self._config.data_parallel_size)
                },
            },
            "unavailable_reason": None,
        }

    def close(self) -> None:
        """Remove only this run's marker; another active run wins safely."""

        try:
            marker = json.loads(self._marker_path.read_text(encoding="utf-8"))
            if isinstance(marker, dict) and marker.get("run_id") == self.run_id:
                self._marker_path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass


class BenchmarkTui:
    """A dependency-free terminal page that tolerates redirected stdout."""

    def __init__(self, output: Any, result_dir: Path) -> None:
        self._output = output
        self._result_dir = result_dir
        self._interactive = bool(getattr(output, "isatty", lambda: False)())

    @staticmethod
    def _format_distribution(distribution: dict[str, Any] | None) -> str:
        if distribution is None:
            return "—"
        return f"{distribution['p50']:.1f}/{distribution['p99']:.1f}"

    @staticmethod
    def _format_tpot_distribution(distribution: dict[str, Any] | None) -> str:
        if distribution is None:
            return "—"
        average = distribution.get("avg")
        if average is None:
            # Keep the renderer tolerant of an older saved summary.json.
            return (
                f"{distribution['p50']:.1f}/{distribution['p75']:.1f}/"
                f"{distribution['p90']:.1f}/{distribution['p99']:.1f}"
            )
        return (
            f"{distribution['p50']:.1f}/{distribution['p75']:.1f}/"
            f"{distribution['p90']:.1f}/{distribution['p99']:.1f}/"
            f"{average:.1f}"
        )

    @staticmethod
    def _format_batch(distribution: dict[str, Any] | None) -> str:
        if distribution is None:
            return "—"
        return (
            f"{distribution['min']:.0f}/{distribution['p50']:.1f}/"
            f"{distribution['max']:.0f}"
        )

    @staticmethod
    def _format_tps(tps: dict[str, Any] | None) -> str:
        if tps is None:
            return "—"
        rendered = f"{tps['global']:.2f}/{tps['per_card_median']:.2f}"
        per_card_p99 = tps.get("per_card_p99")
        if per_card_p99 is None:
            return rendered
        return f"{rendered}/{per_card_p99:.2f}"

    @staticmethod
    def _format_prefix_cache(
        prefix_cache: dict[str, Any],
        prefix_warmup: dict[str, Any],
    ) -> str:
        if prefix_cache["mode"] == "disabled":
            return "OFF"
        unverified = (
            prefix_cache.get("verification")
            == PREFIX_CACHE_VERIFICATION_BEST_EFFORT
        )
        marker = "U " if unverified else ""
        warmup_status = prefix_warmup["status"]
        if warmup_status == "running":
            progress = prefix_warmup["progress"]
            formatted = (
                f"P{progress['completed']}/{progress['planned']} "
                f"C{progress['cold']}/H{progress['hits']}"
            )
            if progress["telemetry_missing"]:
                formatted += f"/?{progress['telemetry_missing']}"
            return marker + formatted
        if warmup_status == "skipped":
            if "repeated_prompt_content" in prefix_warmup["message"]:
                return marker + "SKIP repeat"
            return marker + "SKIP no-new"
        if warmup_status == "error":
            return marker + "ERR warm"
        measurement = prefix_cache["measurement"]
        if measurement["completed"] == 0:
            if warmup_status == "ok":
                progress = prefix_warmup["progress"]
                formatted = f"C{progress['cold']}/H{progress['hits']}"
                if progress["telemetry_missing"]:
                    formatted += f"/?{progress['telemetry_missing']}"
                return marker + formatted
            return marker + "PEND"
        return marker + (
            f"H{measurement['hits']}/M{measurement['misses']}/"
            f"?{measurement['telemetry_missing']}"
        )

    @staticmethod
    def _format_prefix_cache_capability(
        capability: dict[str, Any],
    ) -> str:
        status = capability["status"]
        if status == "unverified":
            return (
                "Prefix APC probe: SKIPPED "
                "(best-effort warmup; cache hit is unverified)"
            )
        if status == "passed":
            cached = ", ".join(
                f"DP{result['dp_rank']}={result['cached_tokens']}"
                for result in capability["replay_results"]
            )
            return (
                "Prefix APC probe: PASS "
                f"cached_tokens[{cached}] "
                f"min={capability['minimum_cached_tokens_for_hit']}"
            )
        if status == "failed":
            return "Prefix APC probe: FAILED (see Errors / summary.json)"
        if status == "completed":
            return "Prefix APC probe: validating replay telemetry"
        return "Prefix APC probe: pending before long warmup"

    def render(self, snapshot: dict[str, Any], *, final: bool = False) -> str:
        rows: list[list[str]] = []
        staged_prefix_warmup = snapshot["config"]["staged_prefix_warmup"]
        prefix_cache_verification = snapshot["config"].get(
            "prefix_cache_verification", PREFIX_CACHE_VERIFICATION_REQUIRED
        )
        approximate_sse_decode_metrics = snapshot["config"].get(
            "uses_approximate_sse_decode_metrics", False
        )
        for level in snapshot["levels"]:
            progress = level["progress"]
            decode = level["decode_telemetry"]
            success = (
                f"{progress['ok']}/{progress['completed']}/{progress['scheduled']}"
            )
            if progress["completed"] < progress["scheduled"]:
                success += (
                    f" (P{progress['submitted']} D{progress['decode_observed']})"
                )
            row = [
                f"B{level['requested_per_card']}",
                success,
                self._format_distribution(level["request_metrics_ms"]["ttft"]),
                self._format_distribution(level["request_metrics_ms"]["e2e"]),
                self._format_batch(decode["batch"]),
                self._format_tpot_distribution(decode["tpot_ms"]),
                self._format_tps(decode["tps"]),
            ]
            if staged_prefix_warmup:
                row.append(
                    self._format_prefix_cache(
                        level["prefix_cache"], level["prefix_warmup"]
                    )
                )
            rows.append(row)
        phase = "FINAL" if final else "LIVE"
        lines = [
            (
                "════ DSA "
                f"{snapshot['config']['prompt_tokens']} token benchmark · "
                f"{phase} · refresh 1s ════"
            ),
            (
                f"elapsed={snapshot['elapsed_ms'] / 1000.0:.0f}s "
                f"active=/Card B{snapshot['active_level'] or '-'} "
                f"results={self._result_dir}"
            ),
            (
                "Success = OK / completed / scheduled; P = submitted; "
                "D = first token observed; "
                + (
                    "≈ = client-SSE approximation, not a FULL-graph proof"
                    if approximate_sse_decode_metrics
                    else "— = no qualifying full-batch worker graph sample yet"
                )
            ),
            render_box_table(
                [
                    "Req/Card",
                    "Success",
                    "TTFT ms\np50/p99",
                    "E2E ms\np50/p99",
                    (
                        "Decode Batch ≈\nmin/p50/max"
                        if approximate_sse_decode_metrics
                        else "Decode Batch\nmin/p50/max"
                    ),
                    (
                        "Decode TPOT ms ≈\np50/p75/p90/p99/avg"
                        if approximate_sse_decode_metrics
                        else "Decode TPOT ms\np50/p75/p90/p99/avg"
                    ),
                    (
                        "Decode TPS ≈\nG/C/P99C"
                        if approximate_sse_decode_metrics
                        else "Decode TPS\nG/C/P99C"
                    ),
                ]
                + (
                    [
                        (
                            "Prefix Cache\nWarm P C/H/? · H/M/?"
                            if prefix_cache_verification
                            == PREFIX_CACHE_VERIFICATION_REQUIRED
                            else "Prefix Cache\nWarm P C/H/? · UNVERIFIED"
                        )
                    ]
                    if staged_prefix_warmup
                    else []
                ),
                rows,
            ),
        ]
        if staged_prefix_warmup:
            lines.insert(
                3,
                self._format_prefix_cache_capability(
                    snapshot["prefix_cache_capability"]
                ),
            )
        if final and snapshot["errors"]:
            lines.append("Errors: " + "; ".join(snapshot["errors"]))
        return "\n".join(lines)

    def refresh(self, snapshot: dict[str, Any], *, final: bool = False) -> None:
        page = self.render(snapshot, final=final)
        if self._interactive:
            self._output.write("\x1b[H\x1b[2J" + page + "\n")
        else:
            self._output.write(page + "\n")
        self._output.flush()


@dataclass(frozen=True)
class LevelRun:
    results: list[Result]
    max_running: float | None
    max_waiting: float | None
    profile: "BenchmarkDecodeProfile" | None


@dataclass(frozen=True)
class BenchmarkDecodeProfile:
    """Outcome of one decode trace captured inside a capacity level."""

    level: int
    steps: int
    status: str
    message: str
    started_at: float | None = None
    trace_dirs: tuple[Path, ...] = ()
    kernel_evidence: tuple[tuple[Path, int], ...] = ()


class BenchmarkDecodeProfileCoordinator:
    """Coordinate one equal-length decode trace across every DP worker group.

    The capacity client owns one streaming thread per request.  It uses the
    configured warm-up decode tokens from every request as the safe
    client-observable signal that all per-card rows are decoding.  The profiler
    controls are then issued concurrently to every DP worker group. The
    serving script configures ``ignore_frontend=true``: API frontend processes
    do not own torch-profiler state, so a control request may be load-balanced
    without a duplicate frontend start/stop. The worker-owned native profiler
    advances its configured schedule from real model forwards; client SSE is
    used only to arm the capture after every request is decoding.
    """

    def __init__(
        self,
        config: ServiceConfig,
        *,
        level: int,
        steps: int,
        expected_requests: set[tuple[str, int]],
    ) -> None:
        self._config = config
        self._level = level
        self._steps = steps
        self._expected_requests = frozenset(expected_requests)
        self._lock = threading.Lock()
        self._decode_tokens = {
            request: 0 for request in self._expected_requests
        }
        self._profiled_tokens = {
            request: 0 for request in self._expected_requests
        }
        self._start_thread: threading.Thread | None = None
        self._stop_thread: threading.Thread | None = None
        self._profile_active = False
        self._stop_requested = False
        self._profile_started_at: float | None = None
        self._error: str | None = None

    def observe_output(self, case_id: str, dp_rank: int, token_count: int) -> None:
        """Record one streamed output without blocking the request reader."""

        request = (case_id, dp_rank)
        if request not in self._expected_requests or token_count <= 0:
            return

        start_thread: threading.Thread | None = None
        with self._lock:
            self._decode_tokens[request] += token_count
            if self._profile_active:
                self._profiled_tokens[request] += token_count
            elif (
                self._start_thread is None
                and all(
                    tokens >= PROFILE_DECODE_WARMUP_TOKENS
                    for tokens in self._decode_tokens.values()
                )
            ):
                start_thread = threading.Thread(
                    target=self._start_profiles,
                    name=f"benchmark-profile-start-L{self._level}",
                    daemon=True,
                )
                self._start_thread = start_thread

        if start_thread is not None:
            start_thread.start()

    def _control_all_profiles(self, action: str) -> None:
        """Send one worker-only control request to every DP rank concurrently."""

        errors: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self._config.data_parallel_size
        ) as executor:
            futures = {
                executor.submit(
                    control_profiler,
                    self._config,
                    action,
                    dp_rank=dp_rank,
                ): dp_rank
                for dp_rank in range(self._config.data_parallel_size)
            }
            for future in concurrent.futures.as_completed(futures):
                dp_rank = futures[future]
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001 - aggregate rank failures.
                    errors.append(f"DP{dp_rank}: {exc}")
        if errors:
            raise TestError(f"{action}_profile failed on " + "; ".join(errors))

    def _start_profiles(self) -> None:
        started_at = time.time()
        print(
            "BENCHMARK_DECODE_PROFILE_START "
            f"level={self._level} dp_size={self._config.data_parallel_size} "
            f"warmup_tokens={PROFILE_DECODE_WARMUP_TOKENS} steps={self._steps} "
            "condition=all_requests_completed_decode_warmup",
            flush=True,
        )
        try:
            self._control_all_profiles("start")
        except Exception as exc:  # noqa: BLE001 - preserve all DP failure context.
            with self._lock:
                self._error = str(exc)
            # A partial start must not leave another DP profiler running.
            try:
                self._control_all_profiles("stop")
            except Exception as stop_exc:  # noqa: BLE001 - append cleanup failure.
                with self._lock:
                    self._error = f"{self._error}; cleanup stop failed: {stop_exc}"
            return

        with self._lock:
            self._profile_started_at = started_at
            self._profile_active = True
        print(
            "BENCHMARK_DECODE_PROFILE_ACTIVE "
            f"level={self._level} dp_ranks=0..{self._config.data_parallel_size - 1}",
            flush=True,
        )

    def _stop_profiles(self, *, reason: str) -> None:
        try:
            self._control_all_profiles("stop")
        except Exception as exc:  # noqa: BLE001 - preserve all DP failure context.
            with self._lock:
                self._error = str(exc)
        finally:
            with self._lock:
                self._profile_active = False
            print(
                "BENCHMARK_DECODE_PROFILE_STOP "
                f"level={self._level} reason={reason}",
                flush=True,
            )

    def finalize(self) -> BenchmarkDecodeProfile:
        """Close any active profiler after the benchmark requests complete."""

        start_thread = self._start_thread
        if start_thread is not None:
            start_thread.join()

        stop_thread: threading.Thread | None = None
        with self._lock:
            if self._error is None and self._start_thread is None:
                self._error = (
                    "not all benchmark requests reached decode; profiler was not started"
                )
            if self._profile_active and self._stop_thread is None:
                self._stop_requested = True
                stop_thread = threading.Thread(
                    target=self._stop_profiles,
                    kwargs={"reason": "benchmark level completed after native schedule"},
                    name=f"benchmark-profile-cleanup-L{self._level}",
                    daemon=True,
                )
                self._stop_thread = stop_thread
            elif self._stop_thread is not None:
                stop_thread = self._stop_thread

        if stop_thread is not None:
            if stop_thread.ident is None:
                stop_thread.start()
            stop_thread.join()

        with self._lock:
            error = self._error
            started_at = self._profile_started_at
            profiled_tokens = tuple(self._profiled_tokens.values())

        if error is not None:
            return BenchmarkDecodeProfile(
                level=self._level,
                steps=self._steps,
                status="error",
                message=error,
            )
        if started_at is None:
            return BenchmarkDecodeProfile(
                level=self._level,
                steps=self._steps,
                status="error",
                message="profiler start did not record a trace timestamp",
            )
        if not all(tokens >= self._steps for tokens in profiled_tokens):
            return BenchmarkDecodeProfile(
                level=self._level,
                steps=self._steps,
                status="error",
                message=(
                    "profile window ended before every request reached "
                    f"{self._steps} token IDs"
                ),
            )

        return BenchmarkDecodeProfile(
            level=self._level,
            steps=self._steps,
            status="captured",
            message=(
                f"all {len(self._expected_requests)} requests stayed in decode "
                f"for at least {self._steps} client-observed token IDs; "
                "worker trace length is controlled by the native schedule"
            ),
            started_at=started_at,
        )


def load_dotenv() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    path = root / ".env"
    if not path.is_file():
        path = root / ".env.dsa.example"
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def checkout_revision() -> str:
    """Return the source revision so a remote run is tied to its checkout."""

    repo_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return result.stdout.strip() or "unknown"


def parse_benchmark_base_url(raw_value: str, *, port: int) -> str:
    """Validate the one Node-0 API URL used by internal multi-node DP."""

    value = raw_value.strip() or f"http://127.0.0.1:{port}"
    try:
        parsed = urllib.parse.urlsplit(value)
        # Accessing .port verifies a syntactically valid numeric port when one
        # is supplied (and catches values outside the valid range).
        _ = parsed.port
    except ValueError as exc:
        raise TestError(
            "A5_BENCH_BASE_URL must be an absolute http(s) URL for the "
            "Node-0 API endpoint"
        ) from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or not parsed.hostname
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise TestError(
            "A5_BENCH_BASE_URL must be an absolute http(s) URL without a "
            "path, query, or fragment, for example http://node0:8011"
        )
    return value.rstrip("/")


def load_config() -> ServiceConfig:
    env = load_dotenv()
    required = (
        "SERVED_MODEL_NAME",
        "PORT",
        "MAX_MODEL_LEN",
        "MAX_NUM_BATCHED_TOKENS",
        "MAX_NUM_SEQS",
        "MTP_NUM_SPECULATIVE_TOKENS",
        "DATA_PARALLEL_SIZE",
    )
    missing = [name for name in required if not env.get(name)]
    if missing:
        raise TestError(f"missing configuration in .env: {', '.join(missing)}")
    raw_levels = env.get("A5_BENCH_CAPACITY_PER_CARD_LEVELS")
    if raw_levels:
        try:
            levels = tuple(int(item) for item in raw_levels.split(",") if item)
        except ValueError as exc:
            raise TestError(
                "A5_BENCH_CAPACITY_PER_CARD_LEVELS must be comma-separated integers"
            ) from exc
        if not levels or levels != tuple(sorted(set(levels))) or min(levels) <= 0:
            raise TestError(
                "A5_BENCH_CAPACITY_PER_CARD_LEVELS must be strictly increasing positive integers"
            )
    else:
        levels = DEFAULT_LEVELS
    raw_capture_rows = env.get("A5_DSA_CUDAGRAPH_CAPTURE_ROWS")
    if raw_capture_rows:
        try:
            cudagraph_capture_rows = tuple(
                int(item) for item in raw_capture_rows.split(",") if item
            )
        except ValueError as exc:
            raise TestError(
                "A5_DSA_CUDAGRAPH_CAPTURE_ROWS must be comma-separated integers"
            ) from exc
        if (
            not cudagraph_capture_rows
            or cudagraph_capture_rows
            != tuple(sorted(set(cudagraph_capture_rows)))
            or min(cudagraph_capture_rows) <= 0
        ):
            raise TestError(
                "A5_DSA_CUDAGRAPH_CAPTURE_ROWS must be strictly increasing "
                "positive integers"
            )
    else:
        cudagraph_capture_rows = DEFAULT_CUDAGRAPH_CAPTURE_ROWS
    port = int(env["PORT"])
    data_parallel_size = int(env["DATA_PARALLEL_SIZE"])
    max_num_seqs = int(env["MAX_NUM_SEQS"])
    try:
        prompt_variant_stride = int(
            env.get("A5_BENCH_PROMPT_VARIANT_STRIDE", max_num_seqs)
        )
    except ValueError as exc:
        raise TestError(
            "A5_BENCH_PROMPT_VARIANT_STRIDE must be a positive integer"
        ) from exc
    if prompt_variant_stride < max(levels):
        raise TestError(
            "A5_BENCH_PROMPT_VARIANT_STRIDE must be at least the largest "
            "per-card level"
        )
    raw_repeat_prompt = env.get("A5_BENCH_REPEAT_PROMPT_PER_CARD", "false")
    if raw_repeat_prompt not in ("true", "false"):
        raise TestError(
            "A5_BENCH_REPEAT_PROMPT_PER_CARD must be true or false"
        )
    repeat_prompt_per_card = raw_repeat_prompt == "true"
    raw_staged_prefix_warmup = env.get("A5_BENCH_STAGED_PREFIX_WARMUP", "false")
    if raw_staged_prefix_warmup not in ("true", "false"):
        raise TestError(
            "A5_BENCH_STAGED_PREFIX_WARMUP must be true or false"
        )
    staged_prefix_warmup = raw_staged_prefix_warmup == "true"
    prefix_cache_verification = env.get(
        PREFIX_CACHE_VERIFICATION_ENV,
        PREFIX_CACHE_VERIFICATION_REQUIRED,
    ).strip()
    if prefix_cache_verification not in {
        PREFIX_CACHE_VERIFICATION_REQUIRED,
        PREFIX_CACHE_VERIFICATION_BEST_EFFORT,
    }:
        raise TestError(
            f"{PREFIX_CACHE_VERIFICATION_ENV} must be "
            f"{PREFIX_CACHE_VERIFICATION_REQUIRED} or "
            f"{PREFIX_CACHE_VERIFICATION_BEST_EFFORT}"
        )
    # ``load_dotenv`` intentionally supplies the benchmark profile instead of
    # globally overlaying every shell variable.  This explicit escape hatch is
    # different: users commonly enable it for one multi-node invocation, so a
    # shell value must override an unchanged .env file.
    raw_approximate_sse_decode_metrics = os.environ.get(
        APPROXIMATE_SSE_DECODE_METRICS_ENV,
        env.get(APPROXIMATE_SSE_DECODE_METRICS_ENV, "false"),
    )
    if raw_approximate_sse_decode_metrics not in ("true", "false"):
        raise TestError(
            f"{APPROXIMATE_SSE_DECODE_METRICS_ENV} must be true or false"
        )
    allow_approximate_sse_decode_metrics = (
        raw_approximate_sse_decode_metrics == "true"
    )
    try:
        output_tokens = int(
            env.get("A5_BENCH_OUTPUT_TOKENS", DEFAULT_OUTPUT_TOKENS)
        )
    except ValueError as exc:
        raise TestError(
            "A5_BENCH_OUTPUT_TOKENS must be a positive integer"
        ) from exc
    if output_tokens <= 0:
        raise TestError("A5_BENCH_OUTPUT_TOKENS must be a positive integer")
    try:
        dsa_sparse_activation_tokens = int(
            env.get(
                "DSA_SPARSE_ACTIVATION_TOKENS",
                DEFAULT_DSA_SPARSE_ACTIVATION_TOKENS,
            )
        )
    except ValueError as exc:
        raise TestError(
            "DSA_SPARSE_ACTIVATION_TOKENS must be a non-negative integer"
        ) from exc
    if dsa_sparse_activation_tokens < 0:
        raise TestError(
            "DSA_SPARSE_ACTIVATION_TOKENS must be a non-negative integer"
        )
    # Keep the client preflight aligned with the server's automatic generic
    # Prefix Cache contract. The server must retain one maximum-length
    # canonical prefix per configured request row plus one DSA-eligible
    # capability-probe namespace. Repeated benchmark inputs share physical
    # entries at runtime but never weaken this MAX_NUM_SEQS guarantee.
    prefix_catalog_capacity_blocks = (
        (
            (int(env["MAX_MODEL_LEN"]) + PREFIX_CACHE_REMOTE_TAIL_TOKENS - 1)
            // PREFIX_CACHE_REMOTE_TAIL_TOKENS
        )
        * max_num_seqs
        + (
            max(
                PREFIX_CACHE_CAPABILITY_PROMPT_TOKENS,
                dsa_sparse_activation_tokens + 1,
            )
            + PREFIX_CACHE_REMOTE_TAIL_TOKENS
            - 1
        )
        // PREFIX_CACHE_REMOTE_TAIL_TOKENS
    )
    request_timeout_seconds = int(
        env.get("A5_BENCH_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS)
    )
    if request_timeout_seconds <= 0:
        raise TestError(
            "A5_BENCH_TIMEOUT_SECONDS must be a positive integer"
        )
    raw_decode_telemetry_root = env.get(DECODE_TELEMETRY_ROOT_ENV, "").strip()
    decode_telemetry_root: Path | None = None
    if raw_decode_telemetry_root:
        decode_telemetry_root = Path(raw_decode_telemetry_root).expanduser()
        if not decode_telemetry_root.is_absolute():
            raise TestError(
                f"{DECODE_TELEMETRY_ROOT_ENV} must be an absolute path shared "
                "by every DP host"
            )
    try:
        node_count = int(env.get("A5_NODE_COUNT", "1"))
    except ValueError as exc:
        raise TestError("A5_NODE_COUNT must be an integer") from exc
    if node_count <= 0:
        raise TestError("A5_NODE_COUNT must be a positive integer")
    if (
        node_count > 1
        and decode_telemetry_root is None
        and not allow_approximate_sse_decode_metrics
    ):
        raise TestError(
            f"A5_NODE_COUNT={node_count} requires {DECODE_TELEMETRY_ROOT_ENV}: "
            "set an absolute directory on a filesystem shared by every DP host, "
            f"or explicitly set {APPROXIMATE_SSE_DECODE_METRICS_ENV}=true "
            "to use approximate client-SSE Decode metrics"
        )
    raw_prompt_jsonl = env.get("A5_BENCH_PROMPTS_JSONL", "").strip()
    prompt_jsonl: Path | None = None
    if raw_prompt_jsonl:
        prompt_jsonl = Path(raw_prompt_jsonl).expanduser()
        if not prompt_jsonl.is_absolute():
            raise TestError(
                "A5_BENCH_PROMPTS_JSONL must be an absolute client-local path"
            )
        if not prompt_jsonl.is_file():
            raise TestError(
                f"A5_BENCH_PROMPTS_JSONL does not name a readable file: "
                f"{prompt_jsonl}"
            )
    prompt_jsonl_field = env.get("A5_BENCH_PROMPT_FIELD", "question").strip()
    if not prompt_jsonl_field:
        raise TestError("A5_BENCH_PROMPT_FIELD must not be empty")
    prompt_dataset_length_policy = env.get(
        "A5_BENCH_DATASET_LENGTH_POLICY", "truncate"
    ).strip()
    if prompt_dataset_length_policy not in {"strict", "truncate"}:
        raise TestError(
            "A5_BENCH_DATASET_LENGTH_POLICY must be strict or truncate"
        )
    return ServiceConfig(
        base_url=parse_benchmark_base_url(
            env.get("A5_BENCH_BASE_URL", ""),
            port=port,
        ),
        api_key=env.get("API_KEY", "EMPTY"),
        # a5_dsa_serve.sh exposes this exact OpenAI model ID.
        model=env["SERVED_MODEL_NAME"],
        max_model_len=int(env["MAX_MODEL_LEN"]),
        max_num_batched_tokens=int(env["MAX_NUM_BATCHED_TOKENS"]),
        max_num_seqs=max_num_seqs,
        mtp_tokens=int(env["MTP_NUM_SPECULATIVE_TOKENS"]),
        output_tokens=output_tokens,
        data_parallel_size=data_parallel_size,
        levels=levels,
        prompt_variant_stride=prompt_variant_stride,
        repeat_prompt_per_card=repeat_prompt_per_card,
        request_timeout_seconds=request_timeout_seconds,
        staged_prefix_warmup=staged_prefix_warmup,
        prefix_cache_verification=prefix_cache_verification,
        prefix_catalog_capacity_blocks=prefix_catalog_capacity_blocks,
        dsa_sparse_activation_tokens=dsa_sparse_activation_tokens,
        cudagraph_capture_rows=cudagraph_capture_rows,
        decode_telemetry_root=decode_telemetry_root,
        node_count=node_count,
        allow_approximate_sse_decode_metrics=allow_approximate_sse_decode_metrics,
        prompt_jsonl=prompt_jsonl,
        prompt_jsonl_field=prompt_jsonl_field,
        prompt_dataset_length_policy=prompt_dataset_length_policy,
    )


def headers(
    config: ServiceConfig,
    *,
    dp_rank: int | None = None,
    request_id: str | None = None,
) -> dict[str, str]:
    result = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    if dp_rank is not None:
        result["X-data-parallel-rank"] = str(dp_rank)
    if request_id is not None:
        result["X-Request-Id"] = request_id
    return result


def post_json(
    config: ServiceConfig,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: int = 300,
) -> dict[str, Any]:
    request = urllib.request.Request(
        config.base_url + path,
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers=headers(config),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1_000]
        raise TestError(f"POST {path} failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise TestError(f"POST {path} failed: {exc}") from exc


def get_json(
    config: ServiceConfig,
    path: str,
) -> dict[str, Any]:
    request = urllib.request.Request(
        config.base_url + path,
        headers={"Authorization": f"Bearer {config.api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=SERVICE_PROBE_TIMEOUT_SECONDS,
        ) as response:
            return json.loads(response.read())
    except Exception as exc:  # noqa: BLE001 - preserve connection context.
        raise TestError(
            f"GET {config.base_url}{path} failed: {exc}"
        ) from exc


def wait_for_expected_model(config: ServiceConfig) -> None:
    """Wait for the local API frontend, without hiding a wrong service."""

    deadline = time.monotonic() + SERVICE_STARTUP_WAIT_SECONDS
    attempts = 0
    last_error = ""
    while True:
        attempts += 1
        try:
            models = get_json(config, "/v1/models").get("data")
        except TestError as exc:
            last_error = str(exc)
        else:
            if not isinstance(models, list) or config.model not in {
                item.get("id") for item in models if isinstance(item, dict)
            }:
                raise TestError(
                    f"service endpoint {config.base_url} does not expose model "
                    f"{config.model!r}: {models!r}"
                )
            print(
                f"CAPACITY_SERVICE_READY endpoint={config.base_url} "
                f"model={config.model} attempts={attempts}",
                flush=True,
            )
            return

        if time.monotonic() >= deadline:
            raise TestError(
                "service control plane did not become responsive within "
                f"{SERVICE_STARTUP_WAIT_SECONDS}s at {config.base_url}; "
                f"last_error={last_error}"
            )
        if attempts == 1 or attempts % 5 == 0:
            print(
                f"CAPACITY_SERVICE_WAIT endpoint={config.base_url} "
                f"attempt={attempts} last_error={last_error}",
                flush=True,
            )
        time.sleep(SERVICE_RETRY_INTERVAL_SECONDS)


def scheduler_metrics(config: ServiceConfig) -> tuple[float, float] | None:
    """Return service gauges when the metrics endpoint exposes them.

    Metrics do not have a documented DP-rank routing contract, so these are
    observability only and never used to infer per-card request admission.
    """

    def gauge_total(lines: list[str], name: str) -> float | None:
        values: list[float] = []
        for line in lines:
            if not (line.startswith(name + "{") or line.startswith(name + " ")):
                continue
            try:
                values.append(float(line.rsplit(" ", 1)[1]))
            except (IndexError, ValueError):
                continue
        return sum(values) if values else None

    request = urllib.request.Request(config.base_url + "/metrics", method="GET")
    try:
        # Keep a broken observability endpoint from blocking the live page for
        # longer than its advertised refresh interval.
        with urllib.request.urlopen(request, timeout=LIVE_REFRESH_SECONDS) as response:
            lines = response.read().decode("utf-8", errors="replace").splitlines()
    except Exception:  # Metrics are observability only.
        return None
    running = gauge_total(lines, "vllm:num_requests_running")
    waiting = gauge_total(lines, "vllm:num_requests_waiting")
    if running is None or waiting is None:
        return None
    return running, waiting


def tokenize(
    config: ServiceConfig,
    text: str,
    *,
    stage: str,
) -> list[int]:
    """Tokenize once and make an API-frontend stall attributable in the log."""

    started = time.perf_counter()
    print(
        f"CAPACITY_TOKENIZE_BEGIN stage={stage} endpoint=/tokenize "
        f"timeout_s={TOKENIZE_TIMEOUT_SECONDS}",
        flush=True,
    )
    deadline = time.monotonic() + SERVICE_STARTUP_WAIT_SECONDS
    attempts = 0
    last_error = ""
    while True:
        attempts += 1
        try:
            result = post_json(
                config,
                "/tokenize",
                {
                    "model": config.model,
                    "prompt": text,
                    "add_special_tokens": False,
                },
                timeout=TOKENIZE_TIMEOUT_SECONDS,
            )
        except TestError as exc:
            last_error = str(exc)
        else:
            tokens = result.get("tokens")
            if not (
                isinstance(tokens, list)
                and tokens
                and all(isinstance(x, int) for x in tokens)
            ):
                raise TestError(f"/tokenize returned invalid tokens: {result!r}")
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(
                f"CAPACITY_TOKENIZE_DONE stage={stage} tokens={len(tokens)} "
                f"elapsed_ms={elapsed_ms:.0f} attempts={attempts}",
                flush=True,
            )
            return tokens

        if time.monotonic() >= deadline:
            raise TestError(
                f"/tokenize did not become responsive within "
                f"{SERVICE_STARTUP_WAIT_SECONDS}s at {config.base_url}; "
                f"last_error={last_error}"
            )
        print(
            f"CAPACITY_TOKENIZE_WAIT stage={stage} endpoint={config.base_url} "
            f"attempt={attempts} last_error={last_error}",
            flush=True,
        )
        time.sleep(SERVICE_RETRY_INTERVAL_SECONDS)


def benchmark_prompt_tokens(config: ServiceConfig) -> int:
    """Return the largest safe chunk-aligned long prompt for this service.

    The requested completion and speculative MTP tokens share the model's
    context limit. Rounding down avoids a final short prefill chunk, keeping
    the benchmark's prefill shape deterministic while leaving the unused tail
    as context headroom.
    """

    if config.max_num_batched_tokens <= 0:
        raise TestError("MAX_NUM_BATCHED_TOKENS must be a positive integer")
    available_prompt_tokens = (
        config.max_model_len - config.output_tokens - config.mtp_tokens
    )
    capped_prompt_tokens = min(
        MAX_BENCHMARK_PROMPT_TOKENS, available_prompt_tokens
    )
    return (
        capped_prompt_tokens // config.max_num_batched_tokens
    ) * config.max_num_batched_tokens


def prefix_cache_min_cached_tokens_for_prompt(prompt_tokens: int) -> int:
    """Return the exact-one-remote-tail cache-hit threshold for one prompt."""

    if prompt_tokens <= 0:
        raise TestError("prefix-cache prompt tokens must be positive")
    return max(1, prompt_tokens - PREFIX_CACHE_REMOTE_TAIL_TOKENS)


def prefix_cache_min_cached_tokens(config: ServiceConfig) -> int:
    """Return the near-complete cache-hit threshold for a staged benchmark.

    DSA's remote-prefix path replays its exact final 128-token canonical block
    before joining normal decode. The telemetry threshold must therefore leave
    exactly that one block, not a generic scheduler-sized tolerance.
    """

    return prefix_cache_min_cached_tokens_for_prompt(
        benchmark_prompt_tokens(config)
    )


def prefix_cache_capability_prompt_tokens(config: ServiceConfig) -> int:
    """Return a small, block-aligned prompt that must enter DSA PREFILL.

    ``request_cache_layout.plan()`` deliberately routes
    ``prompt_tokens <= sparse_activation_tokens`` through BYPASS. Such a
    prompt cannot populate the immutable Prefix Catalog, so a fixed 4Ki probe
    always false-fails against the default 6144-token threshold. Round the
    minimum strictly-above-threshold length up to a 128-token catalog page.
    """

    if config.dsa_sparse_activation_tokens < 0:
        raise TestError(
            "DSA_SPARSE_ACTIVATION_TOKENS must be a non-negative integer"
        )
    required_tokens = max(
        PREFIX_CACHE_CAPABILITY_PROMPT_TOKENS,
        config.dsa_sparse_activation_tokens + 1,
    )
    prompt_tokens = prefix_cache_blocks_for_tokens(required_tokens) * (
        PREFIX_CACHE_REMOTE_TAIL_TOKENS
    )
    long_prompt_tokens = benchmark_prompt_tokens(config)
    if prompt_tokens > long_prompt_tokens:
        raise TestError(
            "staged prefix warmup cannot build a DSA-eligible capability "
            "probe: need a 128-token-aligned prompt strictly greater than "
            "DSA_SPARSE_ACTIVATION_TOKENS="
            f"{config.dsa_sparse_activation_tokens} (need {prompt_tokens}), "
            f"but benchmark_prompt_tokens={long_prompt_tokens}. Increase "
            "MAX_MODEL_LEN, lower DSA_SPARSE_ACTIVATION_TOKENS, or disable "
            "A5_BENCH_STAGED_PREFIX_WARMUP."
        )
    if prompt_tokens <= PREFIX_CACHE_REMOTE_TAIL_TOKENS:
        raise TestError(
            "staged prefix warmup needs a prompt longer than "
            f"PREFIX_CACHE_REMOTE_TAIL_TOKENS={PREFIX_CACHE_REMOTE_TAIL_TOKENS}; "
            f"got {prompt_tokens}"
        )
    return prompt_tokens


def prefix_cache_blocks_for_tokens(tokens: int) -> int:
    """Return logical 128-token catalog blocks for one immutable prefix."""

    if tokens <= 0:
        raise TestError("prefix-cache block accounting needs positive tokens")
    return (tokens + PREFIX_CACHE_REMOTE_TAIL_TOKENS - 1) // (
        PREFIX_CACHE_REMOTE_TAIL_TOKENS
    )


def prefix_catalog_capacity_requirement(
    config: ServiceConfig,
    *,
    additional_long_prefixes: int = 0,
) -> PrefixCatalogCapacityRequirement:
    """Calculate the minimum staged Prefix Cache contract for one DP.

    The server automatically reserves its generic catalog contract from
    ``MAX_MODEL_LEN * MAX_NUM_SEQS``. The staged client needs either one
    repeated long prefix or one long prefix for every row in its largest
    level. It also performs one DSA-eligible capability probe; automatic
    capacity deliberately reserves that namespace so the full staged run
    does not need an avoidable first LRU eviction.
    ``additional_long_prefixes`` is reserved for a future caller that
    intentionally uses a distinct prompt namespace; the current self-check
    deliberately reuses the matrix's B1 and capability variants.
    """

    if additional_long_prefixes < 0:
        raise TestError("additional long prefix count must be non-negative")
    if not config.levels:
        raise TestError("staged prefix cache needs at least one capacity level")
    long_prompt_tokens = benchmark_prompt_tokens(config)
    capability_probe_tokens = prefix_cache_capability_prompt_tokens(config)
    long_prefix_count = (
        1 if uses_repeated_prompt_content(config) else max(config.levels)
    ) + additional_long_prefixes
    long_prompt_blocks = prefix_cache_blocks_for_tokens(long_prompt_tokens)
    capability_probe_blocks = prefix_cache_blocks_for_tokens(
        capability_probe_tokens
    )
    return PrefixCatalogCapacityRequirement(
        long_prompt_tokens=long_prompt_tokens,
        long_prompt_blocks=long_prompt_blocks,
        long_prefix_count=long_prefix_count,
        capability_probe_tokens=capability_probe_tokens,
        capability_probe_blocks=capability_probe_blocks,
        required_blocks=(long_prefix_count * long_prompt_blocks)
        + capability_probe_blocks,
    )


def validate_prefix_catalog_capacity(
    config: ServiceConfig,
    *,
    additional_long_prefixes: int = 0,
    consumer: str = "staged Prefix Cache benchmark",
) -> PrefixCatalogCapacityRequirement:
    """Fail before warmup when automatic service capacity cannot cover Bn."""

    requirement = prefix_catalog_capacity_requirement(
        config,
        additional_long_prefixes=additional_long_prefixes,
    )
    if config.prefix_catalog_capacity_blocks < requirement.required_blocks:
        raise TestError(
            f"{consumer} needs an automatic Prefix Cache hot set of at least "
            f"{requirement.required_blocks} 128-token blocks per DP rank, got "
            f"{config.prefix_catalog_capacity_blocks}: "
            f"{requirement.long_prefix_count} long prefix(es) * "
            f"{requirement.long_prompt_blocks} blocks "
            f"({requirement.long_prompt_tokens} tokens) + one "
            f"{requirement.capability_probe_blocks}-block DSA-eligible "
            "capability probe. Increase "
            "MAX_MODEL_LEN/MAX_NUM_SEQS only when that is the intended service "
            "contract; do not hand-size DSA_PREFIX_CATALOG_CAPACITY_BLOCKS."
        )
    return requirement


def build_prompt(
    config: ServiceConfig,
    source: PromptSource,
    *,
    prompt_tokens: int,
    variant: int = 0,
    use_dataset: bool = True,
) -> list[int]:
    """Build an exact long prompt from server-validated token IDs.

    A separate ``/tokenize`` round trip per request is unnecessary: rotating
    the validated seed makes deterministic prompt variants without putting the
    preflight at the mercy of every API frontend's tokenizer. In staged prefix
    mode, the identical token list is what allows a later request on the same
    DP rank to reuse the warmed vLLM APC entry. Nonzero variants additionally
    carry a tiny valid-token signature, preventing B12/B16 from wrapping a
    short tokenizer seed back onto an older prompt.

    When a JSONL workload is configured, every normal long capacity request
    uses its one pre-tokenized record. The independent short APC capability
    probe deliberately retains the synthetic source so it cannot pre-warm the
    real dataset prefix.
    """

    if use_dataset and source.uses_dataset:
        if prompt_tokens != benchmark_prompt_tokens(config):
            raise TestError(
                "dataset prompts are only valid for the benchmark's long "
                "chunk-aligned shape; use_dataset=False is required for "
                "the short Prefix Cache capability probe"
            )
        prompt = source.dataset_prompt
        assert prompt is not None
        if len(prompt) != prompt_tokens:
            raise AssertionError(
                "prepared dataset prompt lost its fixed benchmark length"
            )
        return list(prompt)

    seed = source.seed
    marker = source.marker

    if variant == 0:
        # Preserve the legacy B1 prompt and its client-side construction cost.
        prompt = [
            marker if index % 128 == 0 else seed[index % len(seed)]
            for index in range(prompt_tokens)
        ]
        assert len(prompt) == prompt_tokens
        return prompt

    if variant < 0 or variant >= 1 << PROMPT_VARIANT_SIGNATURE_BITS:
        raise TestError(
            "prompt variant must fit the deterministic signature: "
            f"got {variant}, maximum is "
            f"{(1 << PROMPT_VARIANT_SIGNATURE_BITS) - 1}"
        )
    signature_token = next((token for token in seed if token != marker), None)
    if signature_token is None:
        raise TestError(
            "cannot build a unique nonzero prompt variant: tokenized seed "
            "contains no token distinct from the marker"
        )
    # Variant zero is deliberately left byte-for-byte/token-for-token
    # unchanged for historical B1/B2 comparability.  Every nonzero variant
    # starts with a token distinct from the legacy marker, then carries its
    # unsigned binary value in valid token IDs. This avoids rotation wrap
    # collisions when the seed is shorter than B12/B16.
    signature_tokens = {
        0: signature_token,
        **{
            bit_index + 1: (
                marker if variant & (1 << bit_index) else signature_token
            )
            for bit_index in range(PROMPT_VARIANT_SIGNATURE_BITS)
        },
    }
    prompt = [
        signature_tokens.get(
            index,
            marker if index % 128 == 0 else seed[(index + variant) % len(seed)],
        )
        for index in range(prompt_tokens)
    ]
    assert len(prompt) == prompt_tokens
    return prompt


def completion_payload(
    config: ServiceConfig,
    source: PromptSource,
    *,
    max_tokens: int | None = None,
    prompt_tokens: int | None = None,
    variant: int = 0,
    use_dataset: bool = True,
) -> bytes:
    payload = {
        "model": config.model,
        "prompt": build_prompt(
            config,
            source,
            prompt_tokens=(
                benchmark_prompt_tokens(config)
                if prompt_tokens is None
                else prompt_tokens
            ),
            variant=variant,
            use_dataset=use_dataset,
        ),
        "max_tokens": config.output_tokens if max_tokens is None else max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def control_profiler(
    config: ServiceConfig,
    action: str,
    *,
    dp_rank: int,
) -> None:
    """Start or stop one DP worker group's native profiler.

    ``ignore_frontend=true`` keeps profiler state out of API processes. The
    routing header selects the intended DP worker group even if the HTTP
    request is accepted by a different frontend process.
    """

    if action not in {"start", "stop"}:
        raise ValueError(f"unsupported profiler action: {action}")
    request = urllib.request.Request(
        config.base_url + f"/{action}_profile",
        data=b"{}",
        headers=headers(config, dp_rank=dp_rank),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response.read()
            if response.status != 200:
                raise TestError(
                    f"/{action}_profile returned HTTP {response.status}"
                )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1_000]
        raise TestError(
            f"/{action}_profile failed with HTTP {exc.code}: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise TestError(f"/{action}_profile failed: {exc}") from exc


def wait_for_new_profile_traces(started_at: float) -> list[Path]:
    """Return only profiler directories produced by this invocation.

    The service preserves older traces, so accepting every ``*_ascend_pt``
    directory would make a failed run look like it had device evidence.
    """

    repo_root = Path(__file__).resolve().parents[1]
    profile_root = Path(
        load_dotenv().get("A5_DSA_TORCH_PROFILER_DIR")
        or repo_root / ".dsa_torch_profile"
    )
    deadline = time.monotonic() + 60.0
    trace_dirs: list[Path] = []
    while time.monotonic() < deadline:
        trace_dirs = sorted(
            path
            for path in profile_root.rglob("*_ascend_pt")
            if path.is_dir() and path.stat().st_mtime >= started_at - 2.0
        )
        if trace_dirs:
            return trace_dirs
        time.sleep(1)
    raise TestError(
        "profile controls completed but no new *_ascend_pt directory appeared "
        f"in {profile_root}; inspect the "
        "service log for /start_profile and /stop_profile"
    )


def wait_for_npu_kernel_evidence(trace_dirs: list[Path]) -> list[tuple[Path, int]]:
    """Return completed profiler files that contain at least one NPU kernel.

    A trace directory alone proves only that profiler setup ran. Ascend's
    ``kernel_details.csv`` is the native profiler's per-kernel record, so a
    non-empty file is the minimum evidence that the profiled request reached
    the device. This deliberately does not infer anything from host scheduler
    logs or from a momentary utilization sample.
    """

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        evidence: list[tuple[Path, int]] = []
        for trace_dir in trace_dirs:
            for details_path in trace_dir.rglob("kernel_details.csv"):
                try:
                    with details_path.open(encoding="utf-8", newline="") as handle:
                        records = sum(1 for _ in csv.DictReader(handle))
                except (OSError, UnicodeError, csv.Error):
                    continue
                if records:
                    evidence.append((details_path, records))
        if evidence:
            return evidence
        time.sleep(1)
    joined_dirs = ", ".join(str(path) for path in trace_dirs)
    raise TestError(
        "new profiler trace exists but contains no NPU kernel_details.csv "
        f"records after 60s: {joined_dirs}. The request must not be described "
        "as verified device execution; provide this trace and the matching "
        "service logs."
    )


def event_has_output(event: dict[str, Any]) -> bool:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    choice = choices[0]
    if not isinstance(choice, dict):
        return False
    token_ids = choice.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return True
    return isinstance(choice.get("text"), str) and bool(choice["text"])


def call_stream(
    config: ServiceConfig,
    *,
    case_id: str,
    dp_rank: int,
    body: bytes,
    output_observer: Callable[[str, int, int], None] | None = None,
    token_ids_observer: Callable[[str, int, tuple[int, ...]], None] | None = None,
    progress: BenchmarkRunState | None = None,
    level: int | None = None,
) -> Result:
    started = time.perf_counter()
    first_token_at: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    stream_token_events: list[tuple[float, int]] = []
    cached_tokens: int | None = None
    prefix_cache_telemetry_error = ""
    received_terminal_done = False
    request_id = f"a5-capacity-{case_id.lower()}"

    def finish(result: Result) -> Result:
        if progress is not None:
            if level is None:
                raise AssertionError("a live benchmark request must have a level")
            progress.request_finished(level, result)
        return result

    try:
        if progress is None:
            print(
                f"CAPACITY_REQUEST_SUBMIT case={case_id} dp_rank={dp_rank} "
                f"endpoint={config.base_url} route_header=X-data-parallel-rank:{dp_rank} "
                f"request_id={request_id} "
                f"timeout_s={config.request_timeout_seconds}",
                flush=True,
            )
        else:
            if level is None:
                raise AssertionError("a live benchmark request must have a level")
            progress.request_started(level, case_id, dp_rank, started)
        request = urllib.request.Request(
            config.base_url + "/v1/completions",
            data=body,
            headers=headers(
                config,
                dp_rank=dp_rank,
                request_id=request_id,
            ),
            method="POST",
        )
        with urllib.request.urlopen(
            request,
            timeout=config.request_timeout_seconds,
        ) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                raw_event = line[5:].strip()
                if raw_event == "[DONE]":
                    received_terminal_done = True
                    break
                event = json.loads(raw_event)
                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    prompt_tokens_details = usage.get("prompt_tokens_details")
                    if prompt_tokens_details is not None:
                        if not isinstance(prompt_tokens_details, dict):
                            prefix_cache_telemetry_error = (
                                "usage.prompt_tokens_details was not an object"
                            )
                        elif "cached_tokens" not in prompt_tokens_details:
                            prefix_cache_telemetry_error = (
                                "usage.prompt_tokens_details.cached_tokens was absent"
                            )
                        else:
                            raw_cached_tokens = prompt_tokens_details["cached_tokens"]
                            if (
                                isinstance(raw_cached_tokens, int)
                                and not isinstance(raw_cached_tokens, bool)
                                and raw_cached_tokens >= 0
                            ):
                                cached_tokens = raw_cached_tokens
                                prefix_cache_telemetry_error = ""
                            else:
                                prefix_cache_telemetry_error = (
                                    "usage.prompt_tokens_details.cached_tokens "
                                    f"was invalid: {raw_cached_tokens!r}"
                                )
                if event_has_output(event):
                    received_at = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = received_at
                    choices = event.get("choices") or []
                    token_ids = choices[0].get("token_ids") if choices else None
                    token_count = len(token_ids) if isinstance(token_ids, list) else 1
                    stream_token_events.append(
                        ((received_at - started) * 1000.0, token_count)
                    )
                    if token_ids_observer is not None:
                        # The capacity benchmark records only the count to
                        # keep result JSON compact. A correctness self-check
                        # can opt into exact output-ID observation without
                        # creating a second SSE parser.
                        token_ids_observer(
                            case_id,
                            dp_rank,
                            tuple(token_ids) if isinstance(token_ids, list) else (),
                        )
                    # Decode profiling is driven by the live SSE stream. Keep it
                    # ahead of the dashboard: snapshotting every level can hold
                    # BenchmarkRunState's shared lock while serializing a large
                    # result, and must not delay this start/stop signal.
                    if output_observer is not None:
                        output_observer(case_id, dp_rank, token_count)
                    if progress is not None:
                        if level is None:
                            raise AssertionError(
                                "a live benchmark request must have a level"
                            )
                        progress.observe_output(
                            level, case_id, dp_rank, received_at, token_count
                        )
            finished = time.perf_counter()
            if not received_terminal_done:
                return finish(
                    Result(
                        case_id, dp_rank, "error", response.status,
                        "stream ended before terminal [DONE]", started,
                        (
                            (first_token_at - started) * 1000
                            if first_token_at is not None
                            else None
                        ),
                        (finished - started) * 1000, prompt_tokens,
                        completion_tokens, stream_token_events, cached_tokens,
                        prefix_cache_telemetry_error,
                    )
                )
            if first_token_at is None:
                return finish(
                    Result(
                        case_id, dp_rank, "error", response.status,
                        "stream ended without output",
                        started, None, (finished - started) * 1000, prompt_tokens,
                        completion_tokens, stream_token_events, cached_tokens,
                        prefix_cache_telemetry_error,
                    )
                )
            return finish(
                Result(
                    case_id, dp_rank, "ok", response.status, "", started,
                    (first_token_at - started) * 1000,
                    (finished - started) * 1000, prompt_tokens, completion_tokens,
                    stream_token_events, cached_tokens, prefix_cache_telemetry_error,
                )
            )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1_000]
        return finish(
            Result(
                case_id, dp_rank, "http_error", exc.code, detail, started, None,
                (time.perf_counter() - started) * 1000, 0, 0, [],
            )
        )
    except Exception as exc:  # noqa: BLE001 - preserve remote failure context.
        return finish(
            Result(
                case_id, dp_rank, "error", 0, repr(exc), started, None,
                (time.perf_counter() - started) * 1000, 0, 0, [],
            )
        )


def benchmark_prompt_variant(
    config: ServiceConfig,
    *,
    dp_rank: int,
    request_index: int,
) -> int:
    """Return a stable prompt variant independent of selected test levels.

    The optional repeat mode intentionally gives every concurrent request on
    one DP rank the same token prompt while retaining distinct HTTP request
    IDs.  It is a correctness experiment for isolating an MTP batch effect;
    it is not the normal capacity workload.
    """

    if uses_repeated_prompt_content(config):
        return dp_rank * config.prompt_variant_stride
    return dp_rank * config.prompt_variant_stride + request_index


def prefix_cache_capability_variant(config: ServiceConfig, *, dp_rank: int) -> int:
    """Reserve one shared probe prompt outside all capacity-level variants.

    KVAF catalogs are DP-local. Keeping the *token content* shared lets the
    self-check send the same prompt to a foreign rank for its isolation miss,
    then lets that rank's normal warm/replay probe reuse the same catalog
    entry. The variant still sits beyond every rank's long-matrix range.
    """

    if not 0 <= dp_rank < config.data_parallel_size:
        raise TestError(
            f"invalid DP rank for prefix-cache capability probe: {dp_rank}"
        )
    return config.data_parallel_size * config.prompt_variant_stride


def load_prompt_source(config: ServiceConfig) -> PromptSource:
    """Tokenize the synthetic seed and optional one-record JSONL workload.

    Tokenization occurs before telemetry begins and before a capacity request
    is submitted. This keeps text tokenization and JSON parsing outside TTFT,
    E2E, prefill, and decode measurements while preserving the exact token-ID
    list between a staged warmup and later measured requests.
    """

    seed = tuple(
        tokenize(
            config,
            " DSA 128Ki offload performance test payload.",
            stage="seed",
        )
    )
    if not seed:
        raise TestError("synthetic benchmark seed tokenized to an empty list")
    if config.prompt_jsonl is None:
        return PromptSource(seed=seed, marker=seed[-1])

    question: str | None = None
    source_line: int | None = None
    try:
        with config.prompt_jsonl.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                text_line = raw_line.strip()
                if not text_line:
                    continue
                try:
                    record = json.loads(text_line)
                except json.JSONDecodeError as exc:
                    raise TestError(
                        "invalid JSONL record at "
                        f"{config.prompt_jsonl}:{line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(record, dict):
                    raise TestError(
                        "first non-empty JSONL record at "
                        f"{config.prompt_jsonl}:{line_number} is not an object"
                    )
                question = record.get(config.prompt_jsonl_field)
                if not isinstance(question, str) or not question:
                    raise TestError(
                        "first non-empty JSONL record at "
                        f"{config.prompt_jsonl}:{line_number} needs a non-empty "
                        f"string field {config.prompt_jsonl_field!r}"
                    )
                source_line = line_number
                break
    except OSError as exc:
        raise TestError(
            f"cannot read A5_BENCH_PROMPTS_JSONL={config.prompt_jsonl}: {exc}"
        ) from exc

    if question is None or source_line is None:
        raise TestError(
            f"A5_BENCH_PROMPTS_JSONL has no non-empty JSONL record: "
            f"{config.prompt_jsonl}"
        )

    target_tokens = benchmark_prompt_tokens(config)
    tokens = tokenize(
        config,
        question,
        stage=f"dataset-first-record-line{source_line}",
    )
    raw_count = len(tokens)
    if raw_count < target_tokens:
        raise TestError(
            f"first JSONL record at {config.prompt_jsonl}:{source_line} "
            f"tokenized to {raw_count} tokens, below the required benchmark "
            f"prompt length {target_tokens}. Dataset mode never repeats or "
            "pads the question."
        )
    if (
        config.prompt_dataset_length_policy == "strict"
        and raw_count != target_tokens
    ):
        raise TestError(
            f"first JSONL record at {config.prompt_jsonl}:{source_line} "
            f"tokenized to {raw_count} tokens, need exactly {target_tokens} "
            "with A5_BENCH_DATASET_LENGTH_POLICY=strict"
        )
    prompt = tuple(tokens[:target_tokens])
    print(
        "CAPACITY_DATASET_INPUT_READY "
        f"path={config.prompt_jsonl} field={config.prompt_jsonl_field} "
        f"source_line={source_line} requests=all_reuse_one_prompt "
        f"length_policy={config.prompt_dataset_length_policy} "
        f"target_tokens={target_tokens} "
        f"raw_tokens={raw_count}",
        flush=True,
    )
    return PromptSource(
        seed=seed,
        marker=seed[-1],
        dataset_prompt=prompt,
        dataset_raw_token_count=raw_count,
    )


def run_prefix_cache_capability_probe(
    config: ServiceConfig,
    source: PromptSource,
) -> PrefixCacheCapabilityProbe:
    """Prove per-DP native APC behavior before submitting a 128Ki warmup.

    Each DP worker receives one short multi-block prompt, waits for it to
    finish, then receives the exact same prompt on the same routed rank. This
    is intentionally a behavioral probe rather than a private server endpoint:
    it stays valid for normal vLLM APC and detects a cache that is advertised
    but not actually reusable by the request data plane.
    """

    prompt_tokens = prefix_cache_capability_prompt_tokens(config)
    print(
        "PREFIX_CACHE_CAPABILITY_BEGIN "
        f"dp_size={config.data_parallel_size} prompt_tokens={prompt_tokens} "
        f"sparse_activation_tokens={config.dsa_sparse_activation_tokens} "
        f"output={PREFIX_WARMUP_OUTPUT_TOKENS} scope=per_dp_local",
        flush=True,
    )

    def invoke(dp_rank: int) -> tuple[Result, Result]:
        # The exact serialized body is reused. Request IDs remain distinct, as
        # they are not part of a vLLM APC key and should not influence a hit.
        body = completion_payload(
            config,
            source,
            max_tokens=PREFIX_WARMUP_OUTPUT_TOKENS,
            prompt_tokens=prompt_tokens,
            variant=prefix_cache_capability_variant(config, dp_rank=dp_rank),
            use_dataset=False,
        )
        warm = call_stream(
            config,
            case_id=f"PREFIX-PROBE-WARM-DP{dp_rank}",
            dp_rank=dp_rank,
            body=body,
        )
        replay = call_stream(
            config,
            case_id=f"PREFIX-PROBE-REPLAY-DP{dp_rank}",
            dp_rank=dp_rank,
            body=body,
        )
        return warm, replay

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=config.data_parallel_size
    ) as executor:
        pairs = list(executor.map(invoke, range(config.data_parallel_size)))
    warm_results = sorted(
        (warm for warm, _replay in pairs),
        key=lambda result: result.dp_rank,
    )
    replay_results = sorted(
        (replay for _warm, replay in pairs),
        key=lambda result: result.dp_rank,
    )
    return PrefixCacheCapabilityProbe(
        prompt_tokens=prompt_tokens,
        warm_results=warm_results,
        replay_results=replay_results,
    )


def validate_prefix_cache_capability(
    probe: PrefixCacheCapabilityProbe,
) -> None:
    """Fail before long prefill if the service cannot prove APC reuse."""

    warm_ranks = [result.dp_rank for result in probe.warm_results]
    replay_ranks = [result.dp_rank for result in probe.replay_results]
    if (
        not warm_ranks
        or len(set(warm_ranks)) != len(warm_ranks)
        or len(set(replay_ranks)) != len(replay_ranks)
        or set(warm_ranks) != set(replay_ranks)
    ):
        raise TestError(
            "prefix-cache capability probe lost DP-local warm/replay pairing: "
            f"warm_ranks={warm_ranks}, replay_ranks={replay_ranks}"
        )

    expected_output_tokens = PREFIX_WARMUP_OUTPUT_TOKENS
    invalid = [
        result
        for result in (*probe.warm_results, *probe.replay_results)
        if result.status != "ok"
        or result.prompt_tokens != probe.prompt_tokens
        or result.completion_tokens != expected_output_tokens
        or sum(token_count for _, token_count in result.stream_token_events)
        != expected_output_tokens
    ]
    if invalid:
        details = ", ".join(
            f"{result.case_id}@DP{result.dp_rank}"
            f"(status={result.status}, prompt={result.prompt_tokens}, "
            f"output={result.completion_tokens}, error={result.error!r})"
            for result in invalid[:8]
        )
        raise TestError(
            "prefix-cache capability probe request failed before long warmup: "
            f"{details}"
        )

    telemetry_missing = [
        result
        for result in probe.replay_results
        if result.cached_tokens is None or result.prefix_cache_telemetry_error
    ]
    if telemetry_missing:
        details = ", ".join(
            f"DP{result.dp_rank}"
            f"({result.prefix_cache_telemetry_error or 'not returned'})"
            for result in telemetry_missing
        )
        raise TestError(
            "prefix-cache capability probe requires replay SSE "
            "usage.prompt_tokens_details.cached_tokens, but it was not returned: "
            f"{details}. Enable A5_DSA_ENABLE_PREFIX_CACHING=true with "
            "the automatic Prefix Cache layout before starting the service; "
            "a5_dsa_serve.sh plans catalog/HBM capacity and adds "
            "--enable-prefix-caching plus "
            "--enable-prompt-tokens-details. Staged mode fails before any "
            "128Ki prefill."
        )

    minimum_cached_tokens = prefix_cache_min_cached_tokens_for_prompt(
        probe.prompt_tokens
    )
    misses = [
        result
        for result in probe.replay_results
        if result.cached_tokens is not None
        and not result.prefix_cache_telemetry_error
        and result.cached_tokens < minimum_cached_tokens
    ]
    if misses:
        details = ", ".join(
            f"DP{result.dp_rank}(cached_tokens={result.cached_tokens})"
            for result in misses
        )
        raise TestError(
            "prefix-cache capability probe replay was not a near-complete "
            f"same-DP hit; need cached_tokens >= {minimum_cached_tokens}: "
            f"{details}. Do not run the 128Ki staged benchmark against this "
            "service."
        )
    print(
        "PREFIX_CACHE_CAPABILITY_OK "
        f"dp_ranks=0..{len(probe.replay_results) - 1} "
        f"minimum_cached_tokens={minimum_cached_tokens}",
        flush=True,
    )


def prefix_warmup_variants(
    config: ServiceConfig,
    *,
    level: int,
    warmed_prompt_variants: set[tuple[int, int]],
) -> tuple[tuple[int, int, int], ...]:
    """Return this level's previously unwarmed local prompt variants.

    Each DP worker owns an independent prefix cache.  The key consequently
    includes both the rank and the deterministic prompt variant.  Do not use a
    request ID here: vLLM's APC key is prompt content, and request IDs must stay
    unique even when ``repeat_prompt_per_card`` intentionally reuses content.
    """

    planned = set(warmed_prompt_variants)
    new_variants: list[tuple[int, int, int]] = []
    for dp_rank in range(config.data_parallel_size):
        for request_index in range(level):
            variant = benchmark_prompt_variant(
                config,
                dp_rank=dp_rank,
                request_index=request_index,
            )
            key = (dp_rank, variant)
            if key in planned:
                continue
            planned.add(key)
            new_variants.append((dp_rank, request_index, variant))
    return tuple(new_variants)


def run_prefix_warmup_level(
    config: ServiceConfig,
    level: int,
    source: PromptSource,
    *,
    warmed_prompt_variants: set[tuple[int, int]],
    progress: BenchmarkRunState | None = None,
    progress_callback: Callable[[], None] | None = None,
) -> PrefixWarmupRun:
    """Warm only this level's newly introduced prompt variants.

    Warm requests deliberately stay outside ``BenchmarkRunState``: they are a
    cache-preparation phase, not part of the measured concurrent decode batch.
    They still use the same DP routing header and exact prompt token IDs as the
    later measurement request.
    """

    planned = prefix_warmup_variants(
        config,
        level=level,
        warmed_prompt_variants=warmed_prompt_variants,
    )
    if not planned:
        reason = (
            "repeated_prompt_content reuses the DP-local B1 prefix"
            if uses_repeated_prompt_content(config)
            else "all DP-local prompt variants were already warmed"
        )
        print(
            f"PREFIX_WARMUP_SKIP level={level} reason={reason}",
            flush=True,
        )
        return PrefixWarmupRun(level, (), [], status="skipped", message=reason)

    work = [
        (
            f"WARM-L{level}-DP{dp_rank}-R{request_index + 1}",
            dp_rank,
            completion_payload(
                config,
                source,
                max_tokens=PREFIX_WARMUP_OUTPUT_TOKENS,
                variant=variant,
            ),
        )
        for dp_rank, request_index, variant in planned
    ]
    print(
        "PREFIX_WARMUP_BEGIN "
        f"level={level} requests={len(work)} "
        f"new_variants={len(planned)} output={PREFIX_WARMUP_OUTPUT_TOKENS} "
        "scope=per_dp_local",
        flush=True,
    )
    if progress is not None:
        progress.begin_prefix_warmup(
            level,
            tuple((dp_rank, variant) for dp_rank, _request_index, variant in planned),
        )
        if progress_callback is not None:
            progress_callback()
    barrier = threading.Barrier(len(work) + 1)

    def invoke(case_id: str, dp_rank: int, body: bytes) -> Result:
        barrier.wait()
        result = call_stream(
            config,
            case_id=case_id,
            dp_rank=dp_rank,
            body=body,
        )
        if progress is not None:
            progress.record_prefix_warmup_result(level, result)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(work)) as executor:
        futures = [
            executor.submit(invoke, case_id, dp_rank, body)
            for case_id, dp_rank, body in work
        ]
        barrier.wait()
        while not all(future.done() for future in futures):
            concurrent.futures.wait(futures, timeout=LIVE_REFRESH_SECONDS)
            if progress_callback is not None:
                progress_callback()
        results = [future.result() for future in futures]
    if progress_callback is not None:
        progress_callback()
    results.sort(key=lambda result: (result.dp_rank, result.case_id))
    warmup = PrefixWarmupRun(
        level=level,
        new_prompt_variants=tuple(
            (dp_rank, variant) for dp_rank, _request_index, variant in planned
        ),
        results=results,
    )
    counts = BenchmarkRunState._prefix_warmup_counts(
        results,
        telemetry_required=config.uses_strict_prefix_cache_verification,
    )
    print(
        "PREFIX_WARMUP_DONE "
        f"level={level} ok={sum(result.status == 'ok' for result in results)}/"
        f"{len(results)} "
        f"cold={counts['cold']} hit={counts['hits']} "
        f"unknown={counts['telemetry_missing']}",
        flush=True,
    )
    return warmup


def validate_prefix_warmup(config: ServiceConfig, warmup: PrefixWarmupRun) -> None:
    """Reject only a failed warm phase before measurement.

    A warm request that finds an already-resident matching prefix has achieved
    the phase's actual goal: the subsequent measurement can reuse historical
    KV.  In particular, rotating variants are deterministic across benchmark
    invocations, so a prior run may legitimately have populated the catalog.
    The warmup summary retains its cold/hit split for diagnosis, but a hit is
    not a benchmark failure.
    """

    expected_prompt_tokens = benchmark_prompt_tokens(config)
    failures = [
        result
        for result in warmup.results
        if result.status != "ok"
        or result.prompt_tokens != expected_prompt_tokens
        or result.completion_tokens != PREFIX_WARMUP_OUTPUT_TOKENS
        or sum(token_count for _, token_count in result.stream_token_events)
        != PREFIX_WARMUP_OUTPUT_TOKENS
    ]
    if not failures:
        return
    details = ", ".join(
        f"{result.case_id}@DP{result.dp_rank}"
        f"(status={result.status}, prompt={result.prompt_tokens}, "
        f"output={result.completion_tokens}, error={result.error!r})"
        for result in failures[:8]
    )
    raise TestError(
        f"prefix warmup failed at level {warmup.level}; "
        f"expected prompt={expected_prompt_tokens} and "
        f"output={PREFIX_WARMUP_OUTPUT_TOKENS}: {details}"
    )


def validate_prefix_cache_measurement(
    config: ServiceConfig,
    *,
    level: int,
    results: list[Result],
) -> None:
    """Fail closed when staged APC cannot prove a large prompt-cache hit."""

    if not config.uses_strict_prefix_cache_verification:
        return
    telemetry_missing = [
        result
        for result in results
        if result.cached_tokens is None or result.prefix_cache_telemetry_error
    ]
    if telemetry_missing:
        details = ", ".join(
            f"{result.case_id}@DP{result.dp_rank}"
            f"({result.prefix_cache_telemetry_error or 'not returned'})"
            for result in telemetry_missing[:8]
        )
        raise TestError(
            "staged prefix warmup requires SSE "
            "usage.prompt_tokens_details.cached_tokens, but it was not returned "
            f"at level {level}: {details}. Launch with "
            "A5_DSA_ENABLE_PREFIX_CACHING=true; the A5 launcher automatically "
            "plans catalog/HBM capacity. This mode fails closed rather than "
            "reporting a false cache-hot result."
        )

    minimum_cached_tokens = prefix_cache_min_cached_tokens(config)
    misses = [
        result
        for result in results
        if result.cached_tokens is not None
        and not result.prefix_cache_telemetry_error
        and result.cached_tokens < minimum_cached_tokens
    ]
    if misses:
        details = ", ".join(
            f"{result.case_id}@DP{result.dp_rank}"
            f"(cached_tokens={result.cached_tokens})"
            for result in misses[:8]
        )
        raise TestError(
            "staged prefix warmup did not produce a near-complete long-prefix "
            "cache hit "
            f"at level {level}; need cached_tokens >= {minimum_cached_tokens}: "
            f"{details}. Verify that warm and measure use the same DP rank and "
            "that the compatible server's native prefix cache is enabled."
        )
    print(
        "PREFIX_CACHE_HIT_OK "
        f"level={level} requests={len(results)} "
        f"minimum_cached_tokens={minimum_cached_tokens}",
        flush=True,
    )


def run_level(
    config: ServiceConfig,
    level: int,
    source: PromptSource,
    *,
    profile_decode_steps: int | None = None,
    progress: BenchmarkRunState | None = None,
    telemetry: BenchmarkDecodeTelemetry | None = None,
    progress_callback: Callable[[], None] | None = None,
) -> LevelRun:
    work: list[tuple[str, int, bytes]] = []
    for dp_rank in range(config.data_parallel_size):
        for index in range(level):
            work.append(
                (
                    f"L{level}-DP{dp_rank}-R{index + 1}",
                    dp_rank,
                    completion_payload(
                        config,
                        source,
                        variant=benchmark_prompt_variant(
                            config,
                            dp_rank=dp_rank,
                            request_index=index,
                        ),
                    ),
                )
            )
    barrier = threading.Barrier(len(work) + 1)
    profile_coordinator = (
        BenchmarkDecodeProfileCoordinator(
            config,
            level=level,
            steps=profile_decode_steps,
            expected_requests={(case_id, dp_rank) for case_id, dp_rank, _ in work},
        )
        if profile_decode_steps is not None
        else None
    )

    def invoke(case_id: str, dp_rank: int, body: bytes) -> Result:
        barrier.wait()
        return call_stream(
            config,
            case_id=case_id,
            dp_rank=dp_rank,
            body=body,
            output_observer=(
                profile_coordinator.observe_output
                if profile_coordinator is not None
                else None
            ),
            progress=progress,
            level=level if progress is not None else None,
        )

    if progress is not None:
        progress.begin_level(level)
        if telemetry is not None:
            telemetry.begin_level(level)
            progress.set_decode_telemetry(level, telemetry.sample(level))
        if progress_callback is not None:
            progress_callback()
    else:
        print(
            f"\n== {level} parallel {benchmark_prompt_tokens(config)}-token requests per DP card "
            f"({len(work)} global across DP0..DP{config.data_parallel_size - 1}, "
            f"output={config.output_tokens}) ==",
            flush=True,
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(work)) as executor:
        futures = [
            executor.submit(invoke, case_id, dp_rank, body)
            for case_id, dp_rank, body in work
        ]
        barrier.wait()
        max_running: float | None = None
        max_waiting: float | None = None
        metrics_notice_printed = False
        while not all(future.done() for future in futures):
            refresh_started = time.perf_counter()
            metrics = scheduler_metrics(config)
            if metrics is not None:
                running, waiting = metrics
                max_running = running if max_running is None else max(max_running, running)
                max_waiting = waiting if max_waiting is None else max(max_waiting, waiting)
            if progress is not None:
                progress.observe_scheduler_metrics(level, metrics)
                if telemetry is not None:
                    progress.set_decode_telemetry(level, telemetry.sample(level))
                if progress_callback is not None:
                    progress_callback()
            elif metrics is None and not metrics_notice_printed:
                print(
                    "metrics unavailable; use the per-rank HTTP results "
                    "and DSA release logs for capacity evidence",
                    flush=True,
                )
                metrics_notice_printed = True
            time.sleep(
                max(0.0, LIVE_REFRESH_SECONDS - (time.perf_counter() - refresh_started))
            )
        results = [future.result() for future in futures]
    profile = profile_coordinator.finalize() if profile_coordinator is not None else None
    if progress is not None:
        if telemetry is not None:
            progress.set_decode_telemetry(level, telemetry.sample(level))
        if progress_callback is not None:
            progress_callback()
    return LevelRun(
        results=sorted(results, key=lambda result: (result.dp_rank, result.case_id)),
        max_running=max_running,
        max_waiting=max_waiting,
        profile=profile,
    )


def run_prefill_profile(
    config: ServiceConfig,
    source: PromptSource,
) -> None:
    """Capture the NPU work of one real long prefill on DP0.

    This is deliberately a separate, one-output-token request. The profiler
    starts before the completion is submitted and stops immediately after its
    first output. Its trace therefore contains the full chunk-aligned prefill and one
    decode step, which is the device-level answer to whether this is only a
    dummy graph replay or an actual model forward.
    """

    profile_started = False
    profile_started_at = time.time()
    try:
        print("profile-prefill: POST /start_profile before long-context submit", flush=True)
        control_profiler(config, "start", dp_rank=0)
        profile_started = True
        result = call_stream(
            config,
            case_id="PREFILL-PROFILE-DP0",
            dp_rank=0,
            body=completion_payload(
                config,
                source,
                max_tokens=PROFILE_PREFILL_OUTPUT_TOKENS,
            ),
        )
    finally:
        if profile_started:
            print("profile-prefill: POST /stop_profile after first output", flush=True)
            control_profiler(config, "stop", dp_rank=0)

    if result.status != "ok":
        raise TestError(
            "prefill profile request failed: "
            f"status={result.status} http={result.http_status} error={result.error}"
        )
    prompt_tokens = benchmark_prompt_tokens(config)
    if result.prompt_tokens != prompt_tokens:
        raise TestError(
            "prefill profile request reported unexpected prompt length: "
            f"got {result.prompt_tokens}, need {prompt_tokens}"
        )
    if result.completion_tokens != PROFILE_PREFILL_OUTPUT_TOKENS:
        raise TestError(
            "prefill profile request reported unexpected output length: "
            f"got {result.completion_tokens}, need {PROFILE_PREFILL_OUTPUT_TOKENS}"
        )
    trace_dirs = wait_for_new_profile_traces(profile_started_at)
    kernel_evidence = wait_for_npu_kernel_evidence(trace_dirs)
    print(
        f"profile-prefill: OK dp_rank=0 prompt={result.prompt_tokens} "
        f"output={result.completion_tokens} ttft_ms={result.ttft_ms:.0f} "
        f"total_ms={result.total_ms:.0f}",
        flush=True,
    )
    for trace_dir in trace_dirs:
        print(f"profile trace: {trace_dir}", flush=True)
    for details_path, records in kernel_evidence:
        print(
            f"profile NPU kernels: records={records} file={details_path}",
            flush=True,
        )


def verify_config(config: ServiceConfig) -> None:
    if config.data_parallel_size <= 0:
        raise TestError("DATA_PARALLEL_SIZE must be positive")
    prompt_tokens = benchmark_prompt_tokens(config)
    if prompt_tokens <= 0:
        raise TestError(
            f"MAX_MODEL_LEN={config.max_model_len} leaves no full "
            f"MAX_NUM_BATCHED_TOKENS={config.max_num_batched_tokens} prefill "
            f"chunk after output({config.output_tokens}) + MTP({config.mtp_tokens})"
        )
    if config.max_num_seqs < max(config.levels):
        raise TestError(
            f"MAX_NUM_SEQS={config.max_num_seqs} is below test level {max(config.levels)}"
        )
    if config.max_num_batched_tokens >= prompt_tokens:
        raise TestError(
            "MAX_NUM_BATCHED_TOKENS must be below the auto-selected prompt "
            f"length ({prompt_tokens}) so this test exercises chunked prefill, got "
            f"{config.max_num_batched_tokens}"
        )
    if config.uses_strict_prefix_cache_verification:
        uncovered_levels = [
            level
            for level in config.levels
            if not any(row >= level for row in config.cudagraph_capture_rows)
        ]
        if uncovered_levels:
            raise TestError(
                "staged Prefix Cache benchmark has no CUDAGraph row bucket for "
                f"levels {tuple(uncovered_levels)}: set "
                "A5_DSA_CUDAGRAPH_CAPTURE_ROWS to include an equal-or-larger "
                "row (B12/B16 needs 16; exact B12 additionally needs 12), got "
                f"{config.cudagraph_capture_rows}"
            )
        validate_prefix_catalog_capacity(config)


def select_decode_profile_levels(
    config: ServiceConfig,
    *,
    batch: int | None,
    steps: int,
) -> tuple[int, ...]:
    """Validate one optional /Card level and the decode trace window."""

    if steps <= 0:
        raise TestError("--profile-decode-steps must be a positive integer")
    native_steps_raw = load_dotenv().get(
        "A5_DSA_TORCH_PROFILER_ACTIVE_ITERATIONS",
        str(DEFAULT_PROFILE_DECODE_STEPS),
    )
    try:
        native_steps = int(native_steps_raw)
    except ValueError as exc:
        raise TestError(
            "A5_DSA_TORCH_PROFILER_ACTIVE_ITERATIONS must be a positive integer"
        ) from exc
    if native_steps <= 0:
        raise TestError(
            "A5_DSA_TORCH_PROFILER_ACTIVE_ITERATIONS must be a positive integer"
        )
    if steps != native_steps:
        raise TestError(
            f"--profile-decode-steps={steps} requires "
            f"A5_DSA_TORCH_PROFILER_ACTIVE_ITERATIONS={steps}; current "
            f".env config is {native_steps}. Update .env and restart the service "
            "before profiling."
        )
    if batch is not None and batch not in config.levels:
        raise TestError(
            "--profile-decode-batch must be one of "
            f"A5_BENCH_CAPACITY_PER_CARD_LEVELS={config.levels}, got {batch}"
        )
    # Every request completes the warm-up before capture begins. Preserve one
    # further token so the worker-owned native schedule can flush after its
    # requested active forwards.
    required_output_tokens = PROFILE_DECODE_WARMUP_TOKENS + steps + 1
    if config.output_tokens < required_output_tokens:
        raise TestError(
            "A5_BENCH_OUTPUT_TOKENS is too small for in-benchmark decode "
            f"profiling: need at least {required_output_tokens} for "
            f"warmup={PROFILE_DECODE_WARMUP_TOKENS}, profile_steps={steps}, "
            "plus one post-profile decode token"
        )
    return (batch,) if batch is not None else config.levels


def stream_diagnostics(result: Result) -> tuple[int, float, int]:
    """Return emitted IDs and the largest observed gap between SSE outputs."""

    emitted_tokens = 0
    max_gap_ms = 0.0
    gap_after_tokens = 0
    previous_offset_ms: float | None = None
    for offset_ms, token_count in result.stream_token_events:
        if previous_offset_ms is not None:
            gap_ms = offset_ms - previous_offset_ms
            if gap_ms > max_gap_ms:
                max_gap_ms = gap_ms
                gap_after_tokens = emitted_tokens
        emitted_tokens += token_count
        previous_offset_ms = offset_ms
    return emitted_tokens, max_gap_ms, gap_after_tokens


def print_results(config: ServiceConfig, level: int, run: LevelRun) -> None:
    results = run.results
    for result in results:
        ttft = "-" if result.ttft_ms is None else f"{result.ttft_ms:.0f}"
        stream_tokens, max_gap_ms, gap_after_tokens = stream_diagnostics(result)
        print(
            f"{result.case_id}@DP{result.dp_rank}: status={result.status} "
            f"http={result.http_status} "
            f"prompt={result.prompt_tokens} output={result.completion_tokens} "
            f"stream_events={len(result.stream_token_events)} "
            f"stream_tokens={stream_tokens} max_gap_ms={max_gap_ms:.0f} "
            f"gap_after_tokens={gap_after_tokens} ttft_ms={ttft} "
            f"total_ms={result.total_ms:.0f}",
            flush=True,
        )
        if result.completion_tokens and stream_tokens != result.completion_tokens:
            print(
                f"  stream token mismatch: usage={result.completion_tokens} "
                f"sse_delta_ids={stream_tokens}",
                flush=True,
            )
        if result.error:
            print(f"  error: {result.error}", flush=True)
    successful_ttfts = [result.ttft_ms for result in results if result.ttft_ms is not None]
    if successful_ttfts:
        print(
            f"level={level}: ttft_ms min={min(successful_ttfts):.0f} "
            f"median={statistics.median(successful_ttfts):.0f} max={max(successful_ttfts):.0f}",
            flush=True,
        )
    if run.max_running is None:
        return
    print(
        f"level={level}: metrics endpoint max_running={run.max_running:g} "
        f"max_waiting={run.max_waiting or 0:g} (DP scope unspecified)",
        flush=True,
    )


def percentile(values: list[float], fraction: float) -> float:
    """Return a linearly interpolated percentile for one client-side sample."""

    if not values:
        raise TestError("cannot calculate a percentile of an empty sample")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def format_pair(values: list[float], precision: int = 1) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.{precision}f}/{percentile(values, 0.99):.{precision}f}"


def summarize_decode(
    config: ServiceConfig,
    level: int,
    run: LevelRun,
) -> list[str]:
    """Summarize DSV4 Decode TPS separately from steady decode throughput.

    DSV4's ``completion_tokens / [first output, last output]`` metric is
    meaningful for its cache-hot decode workload, where all rows begin Decode
    together. Here, each unique long request has to finish chunked Prefill
    first, so that window also contains the Decode ramp-up.  Keep that as the
    existing ``Decode TPS`` column.  ``Steady TPS`` starts only after every
    row on every DP card produced its first token.  Each card then counts its
    own streamed token IDs until its first row completes, preserving a local
    full-concurrency batch while sharing one global decode start.
    """

    results = run.results
    successful = [
        result
        for result in results
        if result.status == "ok"
        and result.ttft_ms is not None
        and result.completion_tokens == config.output_tokens
        and result.stream_token_events
        and sum(token_count for _, token_count in result.stream_token_events)
        == config.output_tokens
    ]
    if len(successful) != len(results):
        return [
            "OFFLOAD",
            str(level),
            str(level * config.data_parallel_size),
            "N/A",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "REQUEST_FAIL",
        ]

    ttft_ms = [result.ttft_ms for result in successful if result.ttft_ms is not None]
    e2e_ms = [result.total_ms for result in successful]
    global_steady_decode_start = max(
        result.started_at + result.stream_token_events[0][0] / 1000.0
        for result in successful
    )
    rank_results_by_dp: dict[int, list[Result]] = {}
    rank_steady_decode_end: dict[int, float] = {}
    for dp_rank in range(config.data_parallel_size):
        rank_results = [result for result in successful if result.dp_rank == dp_rank]
        if len(rank_results) != level:
            raise TestError(
                f"level {level} expected {level} successful requests on DP{dp_rank}, "
                f"got {len(rank_results)}"
            )
        rank_results_by_dp[dp_rank] = rank_results
        rank_steady_decode_end[dp_rank] = min(
            result.started_at + result.stream_token_events[-1][0] / 1000.0
            for result in rank_results
        )

    tpot_ms: list[float] = []
    for result in successful:
        for previous, current in zip(
            result.stream_token_events, result.stream_token_events[1:]
        ):
            previous_at = result.started_at + previous[0] / 1000.0
            current_at = result.started_at + current[0] / 1000.0
            if (
                previous_at < global_steady_decode_start
                or current_at > rank_steady_decode_end[result.dp_rank]
            ):
                continue
            elapsed_ms = current[0] - previous[0]
            samples = [elapsed_ms / current[1]] * current[1]
            tpot_ms.extend(samples)

    if not tpot_ms:
        return [
            "OFFLOAD",
            str(level),
            str(level * config.data_parallel_size),
            "N/A",
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            "TPOT_UNAVAILABLE",
        ]

    first_output_at = min(
        result.started_at + result.ttft_ms / 1000.0
        for result in successful
        if result.ttft_ms is not None
    )
    last_output_at = max(
        result.started_at + event[0] / 1000.0
        for result in successful
        for event in result.stream_token_events
    )
    decode_window_ms = (last_output_at - first_output_at) * 1000.0
    first_started_at = min(result.started_at for result in successful)
    last_finished_at = max(
        result.started_at + result.total_ms / 1000.0 for result in successful
    )
    e2e_window_ms = (last_finished_at - first_started_at) * 1000.0
    total_tokens = sum(result.completion_tokens for result in successful)
    global_decode_tps = (
        total_tokens * 1000.0 / decode_window_ms if decode_window_ms > 0 else 0.0
    )
    global_e2e_tps = (
        total_tokens * 1000.0 / e2e_window_ms if e2e_window_ms > 0 else 0.0
    )
    per_rank_decode_tps: list[float] = []
    per_rank_e2e_tps: list[float] = []
    per_rank_steady_decode_tps: list[float] = []
    for dp_rank in range(config.data_parallel_size):
        rank_results = rank_results_by_dp[dp_rank]
        rank_first_output = min(
            result.started_at + result.ttft_ms / 1000.0
            for result in rank_results
            if result.ttft_ms is not None
        )
        rank_last_output = max(
            result.started_at + event[0] / 1000.0
            for result in rank_results
            for event in result.stream_token_events
        )
        rank_decode_window_ms = (rank_last_output - rank_first_output) * 1000.0
        rank_tokens = sum(result.completion_tokens for result in rank_results)
        per_rank_decode_tps.append(
            rank_tokens * 1000.0 / rank_decode_window_ms
            if rank_decode_window_ms > 0
            else 0.0
        )
        # A row is known to be decoding after its first SSE event, and remains
        # active until its last event.  Use a single start shared by every DP
        # card, so no rank contributes steady throughput until every rank's
        # full local batch has entered decode.  Each rank keeps its own first
        # completion as the end, excluding its post-batch tail from the rate.
        rank_full_end = rank_steady_decode_end[dp_rank]
        rank_full_window_seconds = rank_full_end - global_steady_decode_start
        if rank_full_window_seconds > 0:
            rank_steady_tokens = sum(
                token_count
                for result in rank_results
                for offset_ms, token_count in result.stream_token_events[1:]
                if global_steady_decode_start
                < result.started_at + offset_ms / 1000.0
                <= rank_full_end
            )
            if rank_steady_tokens:
                per_rank_steady_decode_tps.append(
                    rank_steady_tokens / rank_full_window_seconds
                )
        rank_first_started = min(result.started_at for result in rank_results)
        rank_last_finished = max(
            result.started_at + result.total_ms / 1000.0 for result in rank_results
        )
        rank_e2e_window_ms = (rank_last_finished - rank_first_started) * 1000.0
        per_rank_e2e_tps.append(
            rank_tokens * 1000.0 / rank_e2e_window_ms
            if rank_e2e_window_ms > 0
            else 0.0
        )
    return [
        "OFFLOAD",
        str(level),
        str(level * config.data_parallel_size),
        "N/A",
        format_pair(ttft_ms),
        format_pair(e2e_ms),
        format_pair(tpot_ms, precision=2),
        f"{global_decode_tps:.2f}/{statistics.median(per_rank_decode_tps):.2f}",
        (
            f"{sum(per_rank_steady_decode_tps):.2f}/"
            f"{statistics.median(per_rank_steady_decode_tps):.2f}"
            if len(per_rank_steady_decode_tps) == config.data_parallel_size
            else "N/A"
        ),
        f"{global_e2e_tps:.2f}/{statistics.median(per_rank_e2e_tps):.2f}",
        "OK",
    ]


def render_box_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a compact terminal table without deciding where it is printed."""

    def cell_lines(value: str) -> list[str]:
        lines = str(value).splitlines()
        return lines or [""]

    widths = [max(len(line) for line in cell_lines(header)) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(
                widths[index],
                max(len(line) for line in cell_lines(value)),
            )

    def rule(left: str, middle: str, right: str, fill: str) -> str:
        return left + middle.join(fill * (width + 2) for width in widths) + right

    def render(row: list[str]) -> str:
        cells = [cell_lines(value) for value in row]
        height = max(len(cell) for cell in cells)

        def render_line(line_index: int) -> str:
            values: list[str] = []
            for index, cell in enumerate(cells):
                value = cell[line_index] if line_index < len(cell) else ""
                values.append(f" {value:<{widths[index]}} ")
            return "│" + "│".join(values) + "│"

        return "\n".join(
            render_line(line_index) for line_index in range(height)
        )

    rendered_rows = [
        rule("┌", "┬", "┐", "─"),
        render(headers),
        rule("├", "┼", "┤", "─"),
        *(render(row) for row in rows),
        rule("└", "┴", "┘", "─"),
    ]
    return "\n".join(rendered_rows)


def print_box_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print the same compact terminal table shape used by DSV4."""

    print(render_box_table(headers, rows), flush=True)


def print_level_decode_summary(level: int, row: list[str]) -> None:
    """Print DSV4-style decode metrics before a later level can fail."""

    if row[-1] != "OK":
        print(f"level={level}: TPOT/TPS unavailable ({row[-1]})", flush=True)
        return
    print(
        f"level={level}: TPOT ms p50/p99={row[6]} "
        f"Decode TPS G/C={row[7]} Steady TPS G/C={row[8]} "
        f"E2E TPS G/C={row[9]}",
        flush=True,
    )


def resolve_benchmark_decode_profile(
    profile: BenchmarkDecodeProfile,
) -> BenchmarkDecodeProfile:
    """Wait for trace files only after all capacity levels have finished."""

    if profile.status != "captured":
        return profile
    if profile.started_at is None:
        return replace(
            profile,
            status="error",
            message="profiler capture did not record a trace timestamp",
        )
    try:
        trace_dirs = tuple(wait_for_new_profile_traces(profile.started_at))
        kernel_evidence = tuple(wait_for_npu_kernel_evidence(list(trace_dirs)))
    except TestError as exc:
        return replace(profile, status="error", message=str(exc))
    return replace(
        profile,
        status="ok",
        trace_dirs=trace_dirs,
        kernel_evidence=kernel_evidence,
    )


def print_benchmark_decode_profile(profile: BenchmarkDecodeProfile) -> None:
    """Print capture evidence without changing benchmark result accounting."""

    if profile.status != "ok":
        print(
            "BENCHMARK_DECODE_PROFILE_ERROR "
            f"level={profile.level} steps={profile.steps} error={profile.message}",
            flush=True,
        )
        return
    print(
        "BENCHMARK_DECODE_PROFILE_OK "
        f"level={profile.level} steps={profile.steps} {profile.message}",
        flush=True,
    )
    for trace_dir in profile.trace_dirs:
        print(f"profile trace: {trace_dir}", flush=True)
    for details_path, records in profile.kernel_evidence:
        print(
            f"profile NPU kernels: records={records} file={details_path}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    profile_mode = parser.add_mutually_exclusive_group()
    profile_mode.add_argument(
        "--profile-prefill",
        action="store_true",
        help=(
            "run one real chunk-aligned long request on DP0 and capture its prefill plus "
            "first decode token through vLLM's native profiler"
        ),
    )
    profile_mode.add_argument(
        "--profile-decode",
        action="store_true",
        help=(
            "run the capacity benchmark and capture decode on every configured "
            "per-card batch, unless --profile-decode-batch selects one"
        ),
    )
    parser.add_argument(
        "--profile-decode-batch",
        type=int,
        metavar="BATCH",
        help=(
            "profile only this configured /Card capacity level; by default, "
            "--profile-decode captures every configured level"
        ),
    )
    parser.add_argument(
        "--profile-decode-steps",
        type=int,
        default=DEFAULT_PROFILE_DECODE_STEPS,
        metavar="STEPS",
        help=(
            "worker decode forwards to capture after the fixed eight-token "
            "warm-up; must match the service's "
            "A5_DSA_TORCH_PROFILER_ACTIVE_ITERATIONS "
            f"(default: {DEFAULT_PROFILE_DECODE_STEPS})"
        ),
    )
    args = parser.parse_args(argv)
    if (
        not args.profile_decode
        and (
            args.profile_decode_batch is not None
            or args.profile_decode_steps != DEFAULT_PROFILE_DECODE_STEPS
        )
    ):
        parser.error(
            "--profile-decode-batch and --profile-decode-steps require "
            "--profile-decode"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()
    verify_config(config)
    profile_levels = (
        select_decode_profile_levels(
            config,
            batch=args.profile_decode_batch,
            steps=args.profile_decode_steps,
        )
        if args.profile_decode
        else ()
    )
    revision = checkout_revision()
    print(f"CAPACITY_TEST_SOURCE revision={revision}", flush=True)
    print(
        f"CAPACITY_SERVICE_IDENTITY endpoint={config.base_url} model={config.model} "
        f"output_tokens={config.output_tokens} "
        f"request_timeout_s={config.request_timeout_seconds}",
        flush=True,
    )
    wait_for_expected_model(config)
    print(
        "CAPACITY_INTERNAL_DP_ROUTING_READY "
        "endpoint_verified=true header=X-data-parallel-rank "
        f"ranks=0..{config.data_parallel_size - 1}",
        flush=True,
    )
    if config.node_count > 1 and config.uses_approximate_sse_decode_metrics:
        print(
            "CAPACITY_MULTINODE_TELEMETRY_BYPASS "
            f"nodes={config.node_count} source=client_sse_approximate "
            "warning=not_a_worker_FULL_graph_proof",
            flush=True,
        )
    elif config.node_count > 1:
        assert config.decode_telemetry_root is not None
        print(
            "CAPACITY_MULTINODE_TELEMETRY_READY "
            f"nodes={config.node_count} "
            f"shared_root={config.decode_telemetry_root}",
            flush=True,
        )

    source = load_prompt_source(config)
    print(
        "CAPACITY_INPUT_READY "
        f"mode={'jsonl' if source.uses_dataset else 'synthetic'} "
        "marker_source=seed_last_token "
        "prompt_variants="
        f"{'repeated_per_card' if uses_repeated_prompt_content(config) else 'rotating'} "
        f"stride={config.prompt_variant_stride}",
        flush=True,
    )
    if args.profile_prefill:
        print(
            f"DSA+KVAF native prefill profile: endpoint={config.base_url} "
            f"model={config.model} dp_rank=0 prompt={benchmark_prompt_tokens(config)} "
            f"output={PROFILE_PREFILL_OUTPUT_TOKENS}",
            flush=True,
        )
        print(
            "Contract: profiler starts before the real chunk-aligned long completion is "
            "submitted and stops after its first output; stale traces are "
            "rejected.",
            flush=True,
        )
        run_prefill_profile(config, source)
        return 0
    if args.profile_decode:
        print(
            "DSA+KVAF benchmark decode profile: "
            f"per_card_batches={profile_levels} "
            f"dp_size={config.data_parallel_size} "
            f"warmup_tokens={PROFILE_DECODE_WARMUP_TOKENS} "
            f"profile_steps={args.profile_decode_steps}",
            flush=True,
        )
        print(
            "Contract: every request in every DP rank first completes the "
            "eight-token decode warm-up. The script then starts all DP "
            "profilers concurrently, keeps the same benchmark requests "
            "streaming, and stops all profilers after every row emits the "
            "configured token count.",
            flush=True,
        )

    print(
        f"DSA long-context performance test: endpoint={config.base_url} model={config.model} "
        f"dp_size={config.data_parallel_size} per_card_levels={config.levels} "
        f"prompt_variant_stride={config.prompt_variant_stride} "
        f"repeat_prompt_per_card={config.repeat_prompt_per_card} "
        f"effective_repeated_prompt_content={uses_repeated_prompt_content(config)} "
        f"staged_prefix_warmup={config.staged_prefix_warmup} "
        f"prefix_cache_verification={config.prefix_cache_verification} "
        f"prompt_tokens={benchmark_prompt_tokens(config)} "
        f"output_tokens={config.output_tokens} "
        f"chunk_budget={config.max_num_batched_tokens} "
        f"max_model_len={config.max_model_len} "
        f"cudagraph_capture_rows={config.cudagraph_capture_rows}",
        flush=True,
    )
    print(
        "Expected service log: FINAL_PREFILL_PLAN_READY -> "
        "DSA_KVAF BATCH_PUT_DONE -> PREFILL_RELEASE -> "
        "DSA_A5_LIDU_SIMT_DMA_SHARD -> DSA_KVAF ACCESS_TABLE_READY -> "
        "Replaying aclgraph. KVAF BatchGet executes inside the captured graph "
        "and deliberately has no per-layer service log. KVAF replaces the old "
        "KSC DDR-copy marker.",
        flush=True,
    )
    if config.uses_strict_prefix_cache_verification:
        catalog_requirement = prefix_catalog_capacity_requirement(config)
        print(
            "Prefix cache: staged warmup enabled. Each DP-local stable prompt "
            "variant is warmed once with output=1 before its capacity level; "
            "measurement requires usage.prompt_tokens_details.cached_tokens. "
            "Start the in-tree DSA service with "
            "A5_DSA_ENABLE_PREFIX_CACHING=true; it replays the exact 128-token "
            "remote tail before MTP graph decode. Missing telemetry still fails "
            "closed. Automatic catalog contract per DP: "
            f"{config.prefix_catalog_capacity_blocks} blocks; matrix hot set="
            f"{catalog_requirement.required_blocks} "
            f"({catalog_requirement.long_prefix_count} long * "
            f"{catalog_requirement.long_prompt_blocks} + probe "
            f"{catalog_requirement.capability_probe_blocks}).",
            flush=True,
        )
    elif config.staged_prefix_warmup:
        print(
            "Prefix cache: staged best-effort warmup enabled. Each DP-local "
            "stable prompt variant is still warmed once with output=1 before "
            "its capacity level, but no DSA capability probe or cached_tokens "
            "assertion is used. Summary/TUI marks APC reuse UNVERIFIED.",
            flush=True,
        )
    else:
        print(
            "Prefix cache: staged warmup disabled (default). This test measures "
            "live concurrent requests, not persistent prefix residency.",
            flush=True,
        )

    run_state = BenchmarkRunState(config, revision)
    result_writer = BenchmarkResultWriter()
    tui = BenchmarkTui(sys.stdout, result_writer.run_dir)
    telemetry = (
        None
        if config.uses_approximate_sse_decode_metrics
        else BenchmarkDecodeTelemetry(config)
    )

    def refresh_progress() -> None:
        snapshot = run_state.snapshot()
        result_writer.write_live(snapshot)
        tui.refresh(snapshot)

    # The first page is rendered before the first request is submitted, so all
    # requested levels and their final columns have a stable position.
    refresh_progress()
    benchmark_profiles: list[BenchmarkDecodeProfile] = []
    warmed_prompt_variants: set[tuple[int, int]] = set()
    try:
        if config.uses_strict_prefix_cache_verification:
            capability_probe = run_prefix_cache_capability_probe(config, source)
            run_state.set_prefix_cache_capability(capability_probe)
            refresh_progress()
            try:
                validate_prefix_cache_capability(capability_probe)
            except TestError as exc:
                run_state.set_prefix_cache_capability(
                    replace(capability_probe, status="failed", message=str(exc))
                )
                refresh_progress()
                raise
            run_state.set_prefix_cache_capability(
                replace(capability_probe, status="passed")
            )
            refresh_progress()
        for level in config.levels:
            if config.staged_prefix_warmup:
                # Make the live JSON/TUI show that this level is in cache
                # preparation, without incorrectly treating warm requests as
                # capacity rows.
                run_state.begin_level(level)
                refresh_progress()
                warmup = run_prefix_warmup_level(
                    config,
                    level,
                    source,
                    warmed_prompt_variants=warmed_prompt_variants,
                    progress=run_state,
                    progress_callback=refresh_progress,
                )
                run_state.set_prefix_warmup(warmup)
                refresh_progress()
                validate_prefix_warmup(config, warmup)
                warmed_prompt_variants.update(warmup.new_prompt_variants)
            run = run_level(
                config,
                level,
                source,
                profile_decode_steps=(
                    args.profile_decode_steps if level in profile_levels else None
                ),
                progress=run_state,
                telemetry=telemetry,
                progress_callback=refresh_progress,
            )
            if run.profile is not None:
                benchmark_profiles.append(run.profile)
                run_state.set_profiles(benchmark_profiles)
            failed = [
                result
                for result in run.results
                if result.status != "ok"
                or result.prompt_tokens != benchmark_prompt_tokens(config)
            ]
            if failed:
                raise TestError(
                    f"level {level} failed; stop before interpreting larger levels"
                )
            validate_prefix_cache_measurement(
                config,
                level=level,
                results=run.results,
            )

        resolved_profiles = [
            resolve_benchmark_decode_profile(profile)
            for profile in benchmark_profiles
        ]
        run_state.set_profiles(resolved_profiles)
        profile_errors = [
            profile for profile in resolved_profiles if profile.status != "ok"
        ]
        if profile_errors:
            error = "decode profiling failed at " + ", ".join(
                f"level {profile.level}" for profile in profile_errors
            )
            run_state.add_error(error)
            return 1
        return 0
    except Exception as exc:
        run_state.add_error(str(exc))
        raise
    finally:
        if telemetry is not None:
            telemetry.close()
        final_snapshot = run_state.snapshot(final=True)
        result_writer.write_live(final_snapshot)
        result_writer.write_final(final_snapshot)
        tui.refresh(final_snapshot, final=True)
        print(f"Detailed benchmark JSON: {result_writer.summary_path}", flush=True)
        for profile in final_snapshot["profiles"]:
            print(
                "BENCHMARK_DECODE_PROFILE "
                f"level={profile['level']} steps={profile['steps']} "
                f"status={profile['status']} {profile['message']}",
                flush=True,
            )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
