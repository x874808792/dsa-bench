#!/usr/bin/env python3
"""Native APC runner for vLLM PD-disaggregated serving.

Two PD modes are supported:

* load-balance: submit the complete request wave to the proxy without a DP-rank
  header and without a separate Prefix APC warm-up wave. The proxy chooses P/D
  backends using its normal load-priority scheduler.
* round-robin: deterministic request i -> D(i % D_count), P0 fixed.
  The proxy selects one-rank-per-endpoint backends, preserving warm-up/replay.
* dp-rank (legacy): preserve Native APC's per-DP-rank request matrix and concurrent
  one-token Prefix APC warm-up. The proxy must forward X-data-parallel-rank to
  both P and D, and P affinity must be enabled so a prompt's warm-up and
  measurement are routed to the same P backend.

Inference always follows Benchmark -> Proxy -> P -> KV transfer -> D -> SSE.
The P API is used only for /tokenize; D API(s) are used only for /metrics.
"""
from __future__ import annotations

import argparse
import builtins
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

from pd_round_robin import build_round_robin_plan, route_headers, validate_proxy_contract, validate_rank_counts
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

import benchmark as bench  # type: ignore
import benchmark_native_apc_native as native  # type: ignore


PD_MODES = ("load-balance", "dp-rank", "round-robin")


class PDNativeAPCError(bench.TestError):
    """Invalid PD benchmark configuration or unsupported proxy contract."""


def parse_bool(value: str | bool | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise PDNativeAPCError(f"invalid boolean value: {value!r}")


def parse_endpoint_list(raw: str, *, option_name: str) -> tuple[str, ...]:
    """Parse comma/semicolon-separated HTTP server base URLs."""
    parts = [part.strip().rstrip("/") for part in raw.replace(";", ",").split(",")]
    if not parts or any(not part for part in parts):
        raise PDNativeAPCError(f"{option_name} must contain one or more HTTP base URLs")
    for url in parts:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise PDNativeAPCError(
                f"invalid URL in {option_name}: {url!r}; expected http(s)://host:port"
            )
        if parsed.query or parsed.fragment:
            raise PDNativeAPCError(f"{option_name} URLs must not contain query strings or fragments")
        if parsed.path not in {"", "/"}:
            raise PDNativeAPCError(
                f"{option_name} must be a server base URL without an API path: {url!r}"
            )
    if len(set(parts)) != len(parts):
        raise PDNativeAPCError(f"{option_name} contains duplicate URLs")
    return tuple(parts)


def _read_pd_config(env: dict[str, str], config: Any) -> dict[str, Any]:
    proxy_url = config.base_url.rstrip("/")
    prefill_raw = env.get("A5_BENCH_PD_PREFILL_TOKENIZE_URL", "").strip()
    decode_raw = env.get("A5_BENCH_PD_DECODE_METRICS_URL", "").strip()
    if not proxy_url:
        raise PDNativeAPCError("A5_BENCH_BASE_URL must point to the PD proxy/router")
    if not prefill_raw:
        raise PDNativeAPCError("set A5_BENCH_PD_PREFILL_TOKENIZE_URL to the P API base URL")
    if not decode_raw:
        raise PDNativeAPCError(
            "set A5_BENCH_PD_DECODE_METRICS_URL to one or more D API base URLs for MTP metrics"
        )

    prefill_urls = parse_endpoint_list(
        prefill_raw, option_name="A5_BENCH_PD_PREFILL_TOKENIZE_URL"
    )
    if len(prefill_urls) != 1:
        raise PDNativeAPCError(
            "A5_BENCH_PD_PREFILL_TOKENIZE_URL accepts exactly one tokenizer endpoint"
        )
    decode_urls = parse_endpoint_list(
        decode_raw, option_name="A5_BENCH_PD_DECODE_METRICS_URL"
    )
    # Routing requires every D endpoint; metrics may be a shared global view.
    # Choose sources explicitly, never infer shared ownership from equal values.
    mtp_raw = env.get("A5_BENCH_PD_MTP_METRICS_URL", "").strip()
    mtp_urls = parse_endpoint_list(
        mtp_raw, option_name="A5_BENCH_PD_MTP_METRICS_URL"
    ) if mtp_raw else decode_urls
    if not set(mtp_urls).issubset(decode_urls):
        raise PDNativeAPCError("A5_BENCH_PD_MTP_METRICS_URL must select from the configured D endpoints")

    expected_raw = env.get("A5_BENCH_PD_EXPECTED_D_ENGINE_COUNT", "").strip()
    try:
        expected_d_engines = int(expected_raw) if expected_raw else None
    except ValueError as exc:
        raise PDNativeAPCError("A5_BENCH_PD_EXPECTED_D_ENGINE_COUNT must be an integer") from exc
    if expected_d_engines is not None and expected_d_engines <= 0:
        raise PDNativeAPCError("A5_BENCH_PD_EXPECTED_D_ENGINE_COUNT must be positive")

    def optional_dp_size(key: str) -> int | None:
        raw = env.get(key, "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError as exc:
            raise PDNativeAPCError(f"{key} must be an integer") from exc
        if value <= 0:
            raise PDNativeAPCError(f"{key} must be positive")
        return value

    return {
        "proxy_url": proxy_url,
        "prefill_tokenize_url": prefill_urls[0],
        "decode_metrics_urls": decode_urls,
        "mtp_metrics_urls": mtp_urls,
        "expected_d_engine_count": expected_d_engines,
        "prefill_dp_size": optional_dp_size("A5_BENCH_PD_PREFILL_DP_SIZE"),
        "decode_dp_size": optional_dp_size("A5_BENCH_PD_DECODE_DP_SIZE"),
        "rank_routing_enabled": parse_bool(
            env.get("A5_BENCH_PD_RANK_ROUTING_ENABLED"), default=False
        ),
        "prefill_affinity_enabled": parse_bool(
            env.get("A5_BENCH_PD_PREFILL_AFFINITY_ENABLED"), default=False
        ),
    }


def validate_pd_mode_config(
    config: Any,
    pd_config: dict[str, Any],
    *,
    mode: str,
) -> None:
    if mode not in PD_MODES:
        raise PDNativeAPCError(f"unsupported --pd-mode={mode!r}; choose one of {PD_MODES}")
    if mode == "load-balance":
        return

    if mode == "round-robin":
        if pd_config["prefill_dp_size"] != 1:
            raise PDNativeAPCError("round-robin currently requires PREFILL_DP_SIZE=1 (fixed P0)")
        if pd_config["decode_dp_size"] != config.data_parallel_size:
            raise PDNativeAPCError("round-robin requires DATA_PARALLEL_SIZE == DECODE_DP_SIZE")
        if config.data_parallel_size < 1:
            raise PDNativeAPCError("Decode DP size must be positive")
        return

    if not pd_config["rank_routing_enabled"]:
        raise PDNativeAPCError(
            "--pd-mode dp-rank requires A5_BENCH_PD_RANK_ROUTING_ENABLED=true; "
            "apply pd_proxy_rank_routing.patch to the proxy first"
        )
    if not pd_config["prefill_affinity_enabled"]:
        raise PDNativeAPCError(
            "--pd-mode dp-rank requires A5_BENCH_PD_PREFILL_AFFINITY_ENABLED=true "
            "and proxy startup with --enable-prefill-affinity"
        )

    expected = int(config.data_parallel_size)
    p_dp = pd_config["prefill_dp_size"]
    d_dp = pd_config["decode_dp_size"]
    if p_dp is None or d_dp is None:
        raise PDNativeAPCError(
            "--pd-mode dp-rank requires A5_BENCH_PD_PREFILL_DP_SIZE and "
            "A5_BENCH_PD_DECODE_DP_SIZE in .env"
        )
    if p_dp != expected or d_dp != expected:
        raise PDNativeAPCError(
            "DP-rank mode requires DATA_PARALLEL_SIZE to equal both backend DP sizes; "
            f"benchmark={expected}, P={p_dp}, D={d_dp}. Phase 1 forwards one common "
            "X-data-parallel-rank to P and D."
        )


def aggregate_mtp_snapshots(
    snapshots: Sequence[dict[str, Any]],
    *,
    urls: Sequence[str],
    num_speculative_tokens: int,
) -> dict[str, Any]:
    """Sum only explicitly selected, non-overlapping engine namespaces.

    Shared multiprocess exporters must be represented by one stable source URL.
    Identical values do not prove shared ownership; overlapping engine labels
    are rejected rather than guessed, namespaced by endpoint, or averaged.
    """
    if not snapshots:
        return {"status": "unavailable", "reason": "no Decode metrics endpoints configured"}
    if len(snapshots) != len(urls) or len(set(urls)) != len(urls):
        return {"status": "unavailable", "reason": "MTP source/snapshot mismatch or duplicate source URL"}
    failures = [
        f"{urls[i]}: {snap.get('reason', 'metrics unavailable')}"
        for i, snap in enumerate(snapshots)
        if snap.get("status") != "ok"
    ]
    if failures:
        return {
            "status": "unavailable",
            "reason": "one or more Decode metrics endpoints unavailable: " + "; ".join(failures),
            "urls": list(urls),
            "partial_snapshots": list(snapshots),
        }

    engine_sources: dict[str, str] = {}
    for url, snap in zip(urls, snapshots):
        engines = snap.get("engine_label_values", [])
        if not engines:
            return {"status": "unavailable", "urls": list(urls),
                    "reason": f"MTP engine labels missing at {url}; coverage cannot be verified"}
        overlap = set(engines).intersection(engine_sources)
        if overlap:
            return {
                "status": "unavailable", "urls": list(urls),
                "reason": "overlapping MTP engine labels across sources: " + ",".join(sorted(overlap))
                          + "; for shared global metrics set A5_BENCH_PD_MTP_METRICS_URL to one D URL",
                "overlapping_engines": sorted(overlap),
            }
        engine_sources.update({engine: url for engine in engines})

    combined: dict[str, Any] = {
        "status": "ok",
        "reason": "",
        "urls": list(urls),
        "source_role": "decode",
        "draft_steps": 0.0,
        "draft_tokens": 0.0,
        "accepted_tokens": 0.0,
        "accepted_tokens_per_position": [0.0] * num_speculative_tokens,
        "engine_label_values": sorted(engine_sources),
        "engine_sources": engine_sources,
        "aggregation_policy": "explicit_sources_disjoint_engines_v1",
        "metrics_found": {},
        "positions_seen": sorted(set.intersection(*(
            set(snap.get("positions_seen", [])) for snap in snapshots
        ))),
    }
    for key in ("draft_steps", "draft_tokens", "accepted_tokens"):
        combined[key] = sum(float(snap.get(key, 0.0)) for snap in snapshots)
    for position in range(num_speculative_tokens):
        combined["accepted_tokens_per_position"][position] = sum(
            float((snap.get("accepted_tokens_per_position") or [0.0] * num_speculative_tokens)[position])
            for snap in snapshots
        )
    for name in ("draft_steps", "draft_tokens", "accepted_tokens", "accepted_per_position"):
        combined["metrics_found"][name] = all(
            bool(snap.get("metrics_found", {}).get(name)) for snap in snapshots
        )
    return combined


def fetch_pd_mtp_metrics_snapshot(
    urls: Sequence[str],
    *,
    num_speculative_tokens: int,
    timeout_seconds: float = 5.0,
    fetch_snapshot: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch MTP counters from D endpoints, never from the PD proxy."""
    if not urls:
        return {"status": "unavailable", "reason": "no MTP sources configured"}
    fetcher = fetch_snapshot or native.fetch_mtp_metrics_snapshot
    def fetch_one(url: str) -> dict[str, Any]:
        return fetcher(
            url,
            num_speculative_tokens=num_speculative_tokens,
            timeout_seconds=timeout_seconds,
        )

    # Metrics reads are independent; parallelize them so a large D endpoint
    # list does not add one timeout interval per endpoint to every snapshot.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(urls), 32)) as pool:
        snapshots = list(pool.map(fetch_one, urls))
    return aggregate_mtp_snapshots(
        snapshots,
        urls=urls,
        num_speculative_tokens=num_speculative_tokens,
    )


def summarize_pd_mtp_acceptance(
    before: dict[str, Any], after: dict[str, Any], *,
    num_speculative_tokens: int, expected_dp_size: int | None = None,
) -> dict[str, Any]:
    """Require stable sources and exact distinct-engine coverage for PD deltas."""
    def unavailable(reason: str) -> dict[str, Any]:
        return {"status": "unavailable", "reason": reason,
                "engine_coverage_verified": False, "expected_dp_size": expected_dp_size}

    for name, snap in (("baseline", before), ("final", after)):
        if snap.get("status") != "ok":
            return unavailable(f"{name} metrics unavailable: {snap.get('reason', 'unknown')}")
        engines = set(snap.get("engine_label_values", []))
        if not engines:
            return unavailable(f"{name} MTP engine labels missing")
        if expected_dp_size is not None and len(engines) != expected_dp_size:
            return unavailable(f"{name} MTP engine coverage mismatch: observed={len(engines)}, expected={expected_dp_size}")
        if set(snap.get("positions_seen", [])) != set(range(num_speculative_tokens)):
            return unavailable(f"{name} MTP position counters incomplete")
    if (before.get("urls") != after.get("urls")
            or before.get("engine_sources") != after.get("engine_sources")
            or set(before["engine_label_values"]) != set(after["engine_label_values"])):
        return unavailable("MTP source or engine identity changed between baseline and final snapshot")
    result = native.summarize_mtp_acceptance(
        before, after, num_speculative_tokens=num_speculative_tokens,
        expected_dp_size=expected_dp_size,
    )
    if result.get("status") == "ok":
        result["engine_coverage_verified"] = True if expected_dp_size is not None else None
        result["coverage_note"] = (
            f"Observed {len(set(after['engine_label_values']))} distinct engine labels from stable non-overlapping sources; "
            f"expected={expected_dp_size}. Endpoint identities are not counted as engines."
        )
    result["source_urls"] = after.get("urls", [])
    result["aggregation_policy"] = after.get("aggregation_policy")
    return result


def format_mtp_acceptance(mtp: dict[str, Any]) -> str:
    value = mtp.get("mtp_acceptance_rate_pct")
    return f"MTP_accept={value:.6f}%" if value is not None else "MTP_accept=unavailable"


def make_pd_headers(original_headers: Callable[..., dict[str, str]], *, mode: str) -> Callable[..., dict[str, str]]:
    """Wrap benchmark.py headers: omit physical rank only in load-balance mode."""
    if mode not in PD_MODES:
        raise PDNativeAPCError(f"unsupported PD mode: {mode!r}")

    def wrapped(current_config: Any, *, dp_rank: int | None = None, request_id: str | None = None):
        result = original_headers(current_config, dp_rank=dp_rank, request_id=request_id)
        if mode == "load-balance":
            result.pop("X-data-parallel-rank", None)
        elif mode == "round-robin":
            # Existing per-rank matrix is the inverse of the round-robin plan:
            # global_index = request_index * D + dp_rank. No arrival-order counter.
            result = route_headers(result, dp_rank, current_config.data_parallel_size)
        return result

    return wrapped


def make_pd_completion_payload(
    original_completion_payload: Callable[..., bytes],
    *,
    mode: str,
) -> Callable[..., bytes]:
    """Add a stable per-prompt `user` key only when P affinity is required."""
    if mode not in PD_MODES:
        raise PDNativeAPCError(f"unsupported PD mode: {mode!r}")

    def wrapped(current_config: Any, source: Any, *args: Any, **kwargs: Any) -> bytes:
        body = original_completion_payload(current_config, source, *args, **kwargs)
        if mode == "load-balance":
            return body
        variant = kwargs.get("variant", 0)
        try:
            payload = json.loads(body)
            variant_number = int(variant)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise PDNativeAPCError(f"cannot add P affinity identity to completion payload: {exc}") from exc
        payload["user"] = f"native-apc-pd-affinity-v1-{variant_number}"
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    return wrapped


def summarize_cache_observations(results: Sequence[Any], prompt_tokens: int) -> dict[str, Any]:
    """Report whatever P cached_tokens the proxy propagated, without asserting a hit."""
    values = [
        int(result.cached_tokens)
        for result in results
        if isinstance(getattr(result, "cached_tokens", None), int)
        and not isinstance(result.cached_tokens, bool)
    ]
    missing = len(results) - len(values)
    if not values:
        return {
            "status": "unavailable",
            "requests": len(results),
            "telemetry_missing_requests": missing,
            "reason": "proxy did not propagate P-side cached_tokens telemetry",
        }
    return {
        "status": "observed" if missing == 0 else "partial",
        "requests": len(results),
        "telemetry_missing_requests": missing,
        "minimum_cached_tokens_observed": min(values),
        "maximum_cached_tokens_observed": max(values),
        "mean_cached_tokens_observed": sum(values) / len(values),
        "prompt_tokens": prompt_tokens,
        "minimum_cached_fraction": min(values) / prompt_tokens if prompt_tokens else None,
    }


def summarize_load_balance_steady_tpot(
    results: Sequence[Any], *, decode_warmup_tokens: int
) -> dict[str, Any]:
    """Summarize LB TPOT independently per request; do not require APC overlap.

    Load-balance mode intentionally has no Prefix APC warm-up/replay wave. The
    proxy may send requests to different P/D instances and their Decode streams
    need not overlap. Therefore its steady-state samples are collected from each
    request's own post-warm-up interval and pooled. This is deliberately distinct
    from Native APC's all-requests-active common-window metric used by RR/DP-rank.
    """
    if not results:
        raise PDNativeAPCError("cannot summarize an empty load-balance request batch")
    if decode_warmup_tokens < 1:
        raise PDNativeAPCError("decode_warmup_tokens must be >= 1")

    samples_ms: list[float] = []
    request_windows_ms: list[float] = []
    request_sample_counts: dict[str, int] = {}
    failures: list[str] = []

    for result in results:
        case_id = str(getattr(result, "case_id", "<unknown>"))
        events = [
            (float(result.started_at) + float(offset_ms) / 1000.0, int(token_count))
            for offset_ms, token_count in result.stream_token_events
            if int(token_count) > 0
        ]
        if len(events) < 2:
            failures.append(f"{case_id}: fewer than two positive SSE token events")
            continue

        emitted = 0
        warmup_complete_at: float | None = None
        for timestamp, token_count in events:
            emitted += token_count
            if warmup_complete_at is None and emitted >= decode_warmup_tokens:
                warmup_complete_at = timestamp
                break

        if warmup_complete_at is None:
            failures.append(
                f"{case_id}: emitted fewer than {decode_warmup_tokens} decode warm-up tokens"
            )
            continue

        request_end = events[-1][0]
        request_window_ms = (request_end - warmup_complete_at) * 1000.0
        if request_window_ms <= 0:
            failures.append(
                f"{case_id}: no positive per-request steady-state window after "
                f"{decode_warmup_tokens} warm-up tokens"
            )
            continue

        request_samples: list[float] = []
        for previous, current in zip(events, events[1:]):
            previous_at, _previous_count = previous
            current_at, current_count = current
            if (
                previous_at >= warmup_complete_at
                and current_at <= request_end
                and current_at > previous_at
                and current_count > 0
            ):
                per_token_ms = (current_at - previous_at) * 1000.0 / current_count
                request_samples.extend([per_token_ms] * current_count)

        if not request_samples:
            failures.append(
                f"{case_id}: per-request steady-state window contains no measurable SSE token intervals"
            )
            continue

        samples_ms.extend(request_samples)
        request_windows_ms.append(request_window_ms)
        request_sample_counts[case_id] = len(request_samples)

    if failures:
        raise PDNativeAPCError(
            "load-balance per-request TPOT validation failed; " + "; ".join(failures[:12])
        )
    if not samples_ms:
        raise PDNativeAPCError("load-balance mode produced no steady-state TPOT samples")

    median_window = statistics.median(request_windows_ms)
    return {
        "metric": "client_sse_per_request_steady_state_tpot",
        "window_scope": "per_request",
        "apc_common_window_required": False,
        "aggregation": "pooled_per_request_token_intervals",
        "avg_ms": statistics.mean(samples_ms),
        "p50_ms": statistics.median(samples_ms),
        "p95_ms": bench.percentile(samples_ms, 0.95),
        "p99_ms": bench.percentile(samples_ms, 0.99),
        "sampled_token_intervals": len(samples_ms),
        "request_count": len(request_windows_ms),
        "request_window_ms": {
            "min": min(request_windows_ms),
            "median": median_window,
            "max": max(request_windows_ms),
        },
        # Keep the legacy key so downstream readers do not mistake a missing
        # field for a serialization error. None explicitly means no shared window
        # was required or evaluated in load-balance mode.
        "common_window_ms": None,
        "decode_warmup_tokens_per_request": decode_warmup_tokens,
        "request_sample_counts": request_sample_counts,
    }


def summarize_load_balance_ttft_and_decode_tps(
    results: Sequence[Any],
    *,
    batch_size_per_logical_lane: int,
    logical_lane_count: int,
    tpot_summary: dict[str, Any],
) -> dict[str, Any]:
    """Summarize LB TTFT/TPS without an all-request Decode overlap window.

    The proxy independently schedules P and D for each request. A request can
    finish before another request reaches Decode, so the original benchmark's
    all-DP full-batch window is not a valid precondition here. Global TPS is
    measured over the complete observed token-emission span; request and
    logical-lane TPS are reported separately and are not physical-DP telemetry.
    """
    if not results:
        raise PDNativeAPCError("cannot summarize Load Balance TTFT/Decode TPS for an empty batch")
    if batch_size_per_logical_lane <= 0 or logical_lane_count <= 0:
        raise PDNativeAPCError("logical lane count and batch size must be positive")

    ttft_values: list[float] = []
    per_request_tps: list[float] = []
    first_token_times: list[float] = []
    last_token_times: list[float] = []
    total_output_tokens = 0
    lane_events: dict[int, list[tuple[float, float, int]]] = {}
    request_details: dict[str, dict[str, float | int]] = {}
    failures: list[str] = []

    for result in results:
        case_id = str(getattr(result, "case_id", "<unknown>"))
        if getattr(result, "status", None) != "ok":
            failures.append(f"{case_id}: status={getattr(result, 'status', None)!r}")
            continue

        ttft = getattr(result, "ttft_ms", None)
        if ttft is None or not math.isfinite(float(ttft)) or float(ttft) < 0:
            failures.append(f"{case_id}: missing or invalid TTFT")
            continue

        try:
            started_at = float(result.started_at)
            events = [
                (started_at + float(offset_ms) / 1000.0, int(token_count))
                for offset_ms, token_count in result.stream_token_events
                if int(token_count) > 0
            ]
            completion_tokens = int(result.completion_tokens)
            lane = int(result.dp_rank)
        except (AttributeError, TypeError, ValueError) as exc:
            failures.append(f"{case_id}: incomplete SSE/result metadata: {exc}")
            continue

        if not events:
            failures.append(f"{case_id}: no positive SSE token events")
            continue
        if any(not math.isfinite(at) for at, _ in events):
            failures.append(f"{case_id}: non-finite SSE event timestamp")
            continue
        if completion_tokens <= 0:
            failures.append(f"{case_id}: invalid completion_tokens={completion_tokens}")
            continue
        if lane < 0 or lane >= logical_lane_count:
            failures.append(
                f"{case_id}: logical lane={lane} outside [0, {logical_lane_count})"
            )
            continue

        first_at = events[0][0]
        last_at = events[-1][0]
        request_span_ms = (last_at - first_at) * 1000.0
        if request_span_ms <= 0:
            # One-event streams cannot provide a first-to-last SSE span. Use
            # the already-recorded client Decode duration as an explicit
            # fallback, rather than inventing a cross-request overlap window.
            total_ms = getattr(result, "total_ms", None)
            decode_ms = (
                float(total_ms) - float(ttft)
                if total_ms is not None and math.isfinite(float(total_ms))
                else 0.0
            )
            if decode_ms <= 0:
                failures.append(f"{case_id}: no positive per-request Decode duration")
                continue
            request_span_ms = decode_ms

        request_tps = completion_tokens * 1000.0 / request_span_ms
        if not math.isfinite(request_tps) or request_tps <= 0:
            failures.append(f"{case_id}: invalid per-request Decode TPS")
            continue

        ttft_values.append(float(ttft))
        per_request_tps.append(request_tps)
        first_token_times.append(first_at)
        last_token_times.append(last_at)
        total_output_tokens += completion_tokens
        lane_events.setdefault(lane, []).append((first_at, last_at, completion_tokens))
        request_details[case_id] = {
            "completion_tokens": completion_tokens,
            "decode_span_ms": request_span_ms,
            "decode_tps": request_tps,
            "logical_lane": lane,
        }

    if failures:
        raise PDNativeAPCError(
            "load-balance TTFT/Decode TPS validation failed; " + "; ".join(failures[:12])
        )
    if len(ttft_values) != len(results):
        raise PDNativeAPCError(
            f"Load Balance has {len(ttft_values)} valid requests; expected {len(results)}"
        )

    # This is an end-to-end aggregate emission span, not a simultaneous Decode
    # window: it intentionally includes stagger between the first and last
    # request's token streams.
    aggregate_span_ms = (max(last_token_times) - min(first_token_times)) * 1000.0
    if aggregate_span_ms <= 0:
        raise PDNativeAPCError(
            "load-balance aggregate token-emission span is not positive"
        )
    aggregate_tps = total_output_tokens * 1000.0 / aggregate_span_ms

    lane_tps: dict[str, float] = {}
    for lane in range(logical_lane_count):
        rows = lane_events.get(lane, [])
        if len(rows) != batch_size_per_logical_lane:
            raise PDNativeAPCError(
                f"logical lane {lane} has {len(rows)} requests; "
                f"expected {batch_size_per_logical_lane}"
            )
        lane_start = min(row[0] for row in rows)
        lane_end = max(row[1] for row in rows)
        lane_span_ms = (lane_end - lane_start) * 1000.0
        if lane_span_ms <= 0:
            raise PDNativeAPCError(
                f"logical lane {lane} has no positive token-emission span"
            )
        lane_tokens = sum(row[2] for row in rows)
        lane_tps[str(lane)] = lane_tokens * 1000.0 / lane_span_ms

    lane_tps_values = list(lane_tps.values())
    lane_tps_stats = native._metric_stats(lane_tps_values)
    request_tps_stats = native._metric_stats(per_request_tps)

    tpot_avg = float(tpot_summary["avg_ms"])
    tpot_p99 = float(tpot_summary["p99_ms"])
    if tpot_avg <= 0 or tpot_p99 <= 0:
        raise PDNativeAPCError("Load Balance TPOT average and P99 must be positive")

    # Compatibility fields are retained for existing report readers. They are
    # explicitly logical-lane equivalents, never physical per-card values.
    logical_lane_equivalent_tps = batch_size_per_logical_lane * 1000.0 / tpot_avg
    logical_lane_p99c = batch_size_per_logical_lane * 1000.0 / tpot_p99
    decode_tps = {
        "source": "client_sse",
        "finalized": True,
        "batch": {
            "count": int(tpot_summary.get("sampled_token_intervals", 0)),
            "min": float(batch_size_per_logical_lane),
            "p50": float(batch_size_per_logical_lane),
            "max": float(batch_size_per_logical_lane),
        },
        "tpot_ms": {
            "window_scope": "per_request",
            "count": int(tpot_summary.get("sampled_token_intervals", 0)),
            "avg": tpot_avg,
            "p50": float(tpot_summary["p50_ms"]),
            "p95": float(tpot_summary["p95_ms"]),
            "p99": tpot_p99,
        },
        "tps": {
            "global": aggregate_tps,
            "per_card_median": lane_tps_stats["p50"],
            "per_card_p99": logical_lane_p99c,
            "per_logical_lane": lane_tps_stats["p50"],
            "per_logical_lane_stats": lane_tps_stats,
            "per_request_stats": request_tps_stats,
            "per_card_median_semantics": (
                "compatibility alias for median logical-lane emission throughput; not a physical D-rank metric"
            ),
        },
        "tps_basis": (
            "global = total completion tokens / (latest last-SSE-event - earliest first-SSE-event); "
            "per_logical_lane = lane completion tokens / that lane's first-to-last SSE span"
        ),
        "tps_p99_basis": (
            "logical-lane-equivalent batch / pooled per-request steady-state TPOT P99; "
            "not a physical per-rank P99C"
        ),
        "full_batch_window_ms": None,
        "aggregate_token_emission_span_ms": aggregate_span_ms,
        "per_logical_lane": lane_tps,
        "per_request": request_details,
        "unavailable_reason": None,
    }

    return {
        "metric_semantics": (
            "Load Balance client SSE: TTFT per request; aggregate Decode TPS uses the complete "
            "first-to-last token-emission span and does not require all requests to overlap; "
            "per-request and logical-lane rates are estimates, not physical-D-rank or device-step telemetry"
        ),
        "ttft_ms": native._metric_stats(ttft_values),
        "decode_tps": decode_tps,
    }


def pd_result_json(result: Any, *, mode: str) -> dict[str, Any]:
    """Serialize a result without implying physical DP routing in load-balance mode."""
    item = native._result_json(result)
    if mode == "load-balance":
        lane = item.get("dp_rank")
        item["logical_lane"] = lane
        item["dp_rank"] = None
        item["case_id"] = re.sub(r"-DP(\d+)-", r"-LANE\1-", str(item.get("case_id", "")))
    return item


def validate_measurement_results(
    config: Any,
    *,
    level: int,
    results: Sequence[Any],
) -> None:
    expected_prompt = bench.benchmark_prompt_tokens(config)
    expected_count = level * config.data_parallel_size
    if len(results) != expected_count:
        raise PDNativeAPCError(
            f"level {level}: expected {expected_count} requests, got {len(results)}"
        )
    failures: list[str] = []
    for result in results:
        stream_tokens = sum(count for _, count in result.stream_token_events)
        if result.status != "ok":
            failures.append(f"{result.case_id}: status={result.status} error={result.error!r}")
        elif result.prompt_tokens != expected_prompt:
            failures.append(
                f"{result.case_id}: prompt_tokens={result.prompt_tokens}, expected={expected_prompt}"
            )
        elif result.completion_tokens != config.output_tokens or stream_tokens != config.output_tokens:
            failures.append(
                f"{result.case_id}: completion usage/stream={result.completion_tokens}/{stream_tokens}, "
                f"expected={config.output_tokens}"
            )
    if failures:
        raise PDNativeAPCError(
            f"PD measurement failed at batch={level}; " + "; ".join(failures[:12])
        )


def _pd_summary_metadata(
    *,
    config: Any,
    pd_config: dict[str, Any],
    mode: str,
    levels: Sequence[int],
    decode_warmup_tokens: int,
    max_uncached_tokens: int,
    expected_prompt_tokens: int,
) -> dict[str, Any]:
    rank_mode = mode != "load-balance"
    return {
        "schema_version": 5,
        "mode": "native_apc_pd_disaggregated",
        "serving_topology": "prefill_decode_disaggregated",
        "pd_mode": mode,
        "source_revision": bench.checkout_revision(),
        "created_at": datetime.now().astimezone().isoformat(),
        "endpoint": config.base_url,
        "model": config.model,
        "data_parallel_size": config.data_parallel_size,
        "logical_request_lanes": config.data_parallel_size,
        "batch_sizes": list(levels),
        "batch_size_semantics": (
            "requests per physical DP rank" if rank_mode else "requests per logical client lane"
        ),
        "prompt_tokens": bench.benchmark_prompt_tokens(config),
        "expected_prompt_tokens": expected_prompt_tokens,
        "output_tokens": config.output_tokens,
        "decode_warmup_tokens_for_tpot": decode_warmup_tokens,
        "max_uncached_tokens": max_uncached_tokens,
        "warmup_policy": (
            "concurrent one-token Prefix APC warm-up per DP rank before every measured level"
            if rank_mode
            else "disabled; every submitted request belongs to the measured workload"
        ),
        "tpot_semantics": (
            "Load-balance: pool each request's own client-SSE intervals after its decode warm-up; "
            "no cross-request APC common window is required. "
            "Round-robin/DP-rank: client-SSE intervals are restricted to the all-requests-active "
            "common Decode window after every request passes decode_warmup_tokens. "
            "Neither metric is Worker/NPU step timing."
        ),
        "tpot_validation_policy": (
            "per_request_steady_state_no_apc_common_window"
            if mode == "load-balance"
            else "strict_apc_cache_hit_and_all_requests_common_decode_window"
        ),
        "ttft_semantics": (
            "client time from submitting to PD proxy until first Decode SSE output; includes Proxy, P queue/prefill, "
            "P-to-D KV transfer, D first-token work and response transport"
        ),
        "decode_tps_semantics": (
            "Load-balance: global client-SSE completion tokens divided by the complete first-to-last token-emission span; "
            "per-request and logical-lane emission rates are estimates; no all-request overlap window and no physical "
            "D-rank claim. Round-robin/DP-rank: original benchmark-compatible client-SSE full-batch TPOT-derived TPS; "
            "not device-step telemetry."
            if mode == "load-balance"
            else "original benchmark-compatible client-SSE full-batch TPOT-derived TPS over physical DP ranks; "
            "not device-step telemetry"
        ),
        "mtp_acceptance_semantics": (
            "Prometheus counter deltas from explicitly selected D metric sources; "
            "shared global metrics are read once; overlapping engine namespaces are rejected"
        ),
        "pd_disaggregated": {
            "router_url": pd_config["proxy_url"],
            "prefill_tokenize_url": pd_config["prefill_tokenize_url"],
            "decode_metrics_urls": list(pd_config["decode_metrics_urls"]),
            "mtp_metrics_urls": list(pd_config.get("mtp_metrics_urls", pd_config["decode_metrics_urls"])),
            "expected_d_engine_count": pd_config["expected_d_engine_count"],
            "prefill_dp_size": pd_config["prefill_dp_size"],
            "decode_dp_size": pd_config["decode_dp_size"],
            "rank_header_sent": rank_mode,
            "rank_header_name": ("X-PD-Decode-Rank" if mode == "round-robin" else "X-data-parallel-rank" if rank_mode else None),
            "proxy_rank_forwarding_declared": pd_config["rank_routing_enabled"],
            "proxy_prefill_affinity_declared": pd_config["prefill_affinity_enabled"],
            "proxy_routing_contract": pd_config.get("routing_contract"),
            "request_routing_semantics": (
                "Deterministic round-robin plan: i=request_index*D+dp_rank, D rank=i%D; "
                "P0 fixed. X-PD-* headers select immutable startup endpoints, never forwarded as backend DP headers. "
                "Warm-up/replay keep the same prompt and D endpoint. Concurrent wire arrival order is unspecified."
                if mode == "round-robin" else
                "Benchmark sends X-data-parallel-rank for each logical rank; patched proxy forwards it to both P and D. "
                "Proxy still uses its own load-priority backend selection. Stable per-variant user IDs plus "
                "--enable-prefill-affinity pin warm-up/replay to the same P backend."
                if rank_mode
                else "Benchmark omits X-data-parallel-rank; Proxy independently chooses P and D backends using its "
                "normal load-priority scheduler. DATA_PARALLEL_SIZE is only the logical concurrency multiplier."
            ),
            "prefix_cache_semantics": (
                "P-side Prefix Cache is warmed and strict cached_tokens hit validation is applied"
                if rank_mode
                else "No benchmark warm-up and no cache-hit assertion; cached_tokens is reported only when propagated"
            ),
            "transfer_timing_limit": (
                "Phase 1 does not instrument Connector transfer callbacks. TTFT includes the P-to-D path; "
                "exact transfer duration requires Phase 2 P/D Worker or Connector timestamps."
            ),
        },
        "levels": [],
    }


def run_pd_native_apc_benchmark(
    config: Any,
    *,
    levels: Sequence[int],
    pd_mode: str,
    decode_warmup_tokens: int,
    max_uncached_tokens: int,
    expected_prompt_tokens: int,
    pd_config: dict[str, Any],
) -> Path:
    """Run the selected PD mode while reusing Native APC prompt and metric code."""
    levels = tuple(levels)
    if not levels or levels != tuple(sorted(set(levels))) or min(levels) <= 0:
        raise PDNativeAPCError("batch sizes must be strictly increasing positive integers")
    config = replace(config, levels=levels)
    config = native.validate_native_apc_config(
        config,
        expected_prompt_tokens=expected_prompt_tokens,
        decode_warmup_tokens=decode_warmup_tokens,
        max_uncached_tokens=max_uncached_tokens,
    )
    if max(levels) > config.max_num_seqs:
        raise PDNativeAPCError(
            f"largest batch={max(levels)} exceeds MAX_NUM_SEQS={config.max_num_seqs}"
        )
    validate_pd_mode_config(config, pd_config, mode=pd_mode)

    if pd_mode == "round-robin":
        url = pd_config["proxy_url"] + "/pd/routing"
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {config.api_key}"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                contract = json.load(response)
            validate_proxy_contract(contract, config.data_parallel_size,
                                    prefill_url=pd_config["prefill_tokenize_url"],
                                    decode_urls=pd_config["decode_metrics_urls"])
        except Exception as exc:
            raise PDNativeAPCError(f"round-robin proxy preflight failed at {url}: {exc}") from exc
        pd_config = dict(pd_config, routing_contract=contract)

    rank_mode = pd_mode != "load-balance"
    router_url = pd_config["proxy_url"]
    p_tokenize_url = pd_config["prefill_tokenize_url"]
    d_metrics_urls = tuple(pd_config.get("mtp_metrics_urls", pd_config["decode_metrics_urls"]))
    expected_mtp_engines = (pd_config["expected_d_engine_count"]
                            or pd_config["decode_dp_size"] or config.data_parallel_size)

    print(
        "PD_NATIVE_APC_CONFIG "
        f"mode={pd_mode} proxy={router_url} model={config.model} "
        f"logical_lanes={config.data_parallel_size} batch_sizes={levels} "
        f"prompt_tokens={bench.benchmark_prompt_tokens(config)} output_tokens={config.output_tokens} "
        f"requests_per_level={config.data_parallel_size * max(levels)} "
        f"warmup={'concurrent_one_token_per_rank' if rank_mode else 'disabled'} "
        f"rank_header={'endpoint_selection' if pd_mode == 'round-robin' else 'forwarded' if rank_mode else 'omitted'} "
        "metrics=client_sse_tpot_ttft_original_tps_and_d_side_mtp",
        flush=True,
    )
    print(
        "PD_NATIVE_APC_WARNING TTFT includes P-to-D KV transfer; Phase 1 does not expose exact Connector transfer timing. "
        "Client SSE does not prove individual NPU Decode steps.",
        flush=True,
    )
    print(f"PD_MTP_SOURCES urls={','.join(d_metrics_urls)} expected_engines={expected_mtp_engines} "
          "policy=explicit_sources_disjoint_engines_v1", flush=True)

    # The proxy has no /tokenize or /metrics route. Only tokenization goes to P;
    # MTP counters are read from the configured D endpoint(s). Inference stays
    # on config.base_url (the PD proxy) for every warm-up and measured request.
    original_load_prompt_source = bench.load_prompt_source
    original_headers = bench.headers
    original_completion_payload = bench.completion_payload
    original_scheduler_metrics = bench.scheduler_metrics
    original_print = builtins.print

    def load_prompt_source_from_prefill(current_config: Any) -> Any:
        return original_load_prompt_source(replace(current_config, base_url=p_tokenize_url))

    pd_headers = make_pd_headers(original_headers, mode=pd_mode)
    pd_completion_payload = make_pd_completion_payload(
        original_completion_payload, mode=pd_mode
    )

    def pd_print(*args: Any, **kwargs: Any) -> None:
        if len(args) == 1 and isinstance(args[0], str) and not rank_mode:
            message = re.sub(
                r"route_header=X-data-parallel-rank:\d+",
                "route_header=omitted(logical_lane_only)",
                args[0],
            )
            message = re.sub(r"\bdp_rank=(\d+)", r"logical_lane=\1", message)
            message = re.sub(r"-DP(\d+)-", r"-LANE\1-", message)
            message = message.replace("per DP card", "per logical lane")
            message = message.replace("DP0..DP", "LANE0..LANE")
            original_print(message, **kwargs)
            return
        if pd_mode == "round-robin" and len(args) == 1 and isinstance(args[0], str):
            original_print(re.sub(r"route_header=X-data-parallel-rank:(\d+)",
                                 r"route_header=X-PD-Decode-Rank:\1 prefill_rank=0", args[0]), **kwargs)
            return
        original_print(*args, **kwargs)

    bench.load_prompt_source = load_prompt_source_from_prefill
    bench.headers = pd_headers
    bench.completion_payload = pd_completion_payload
    # Proxy example has no /metrics endpoint. Avoid a useless HTTP poll each
    # second inside run_level; MTP is collected directly from D below.
    bench.scheduler_metrics = lambda _config: None
    builtins.print = pd_print

    try:
        phase_start = time.monotonic()
        print("[PD_PROGRESS] WAIT_PROXY_BEGIN", flush=True)
        bench.wait_for_expected_model(config)
        print(
            f"[PD_PROGRESS] WAIT_PROXY_DONE elapsed={time.monotonic() - phase_start:.1f}s",
            flush=True,
        )

        phase_start = time.monotonic()
        source = bench.load_prompt_source(config)
        native.validate_unique_prompt_variants(config, source, levels)
        print(
            f"[PD_PROGRESS] PROMPTS_READY prompt_tokens={bench.benchmark_prompt_tokens(config)} "
            f"elapsed={time.monotonic() - phase_start:.1f}s",
            flush=True,
        )

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        result_dir = Path(bench.__file__).resolve().parent / "result" / f"native-apc-pd-{timestamp}"
        summary_path = result_dir / "summary.json"
        summary = _pd_summary_metadata(
            config=config,
            pd_config=pd_config,
            mode=pd_mode,
            levels=levels,
            decode_warmup_tokens=decode_warmup_tokens,
            max_uncached_tokens=max_uncached_tokens,
            expected_prompt_tokens=expected_prompt_tokens,
        )
        native._write_json(summary_path, summary)

        for level in levels:
            level_start = time.monotonic()
            level_record: dict[str, Any] = {
                "batch_size": level,
                "batch_size_per_dp_rank": level if rank_mode else None,
                "batch_size_per_logical_lane": level if not rank_mode else None,
                "expected_requests": level * config.data_parallel_size,
                "status": "running",
            }
            if pd_mode == "round-robin":
                plan = build_round_robin_plan(config.data_parallel_size, level)
                level_record["round_robin_plan"] = plan
                print(f"PD_ROUND_ROBIN_PLAN batch={level} decode_ranks="
                      + ",".join(str(row["decode_rank"]) for row in plan), flush=True)
            summary["levels"].append(level_record)
            native._write_json(summary_path, summary)
            try:
                if rank_mode:
                    warmup_start = time.monotonic()
                    print(
                        f"[PD_PROGRESS] WARMUP_BEGIN batch={level} "
                        f"requests={level * config.data_parallel_size}",
                        flush=True,
                    )
                    warmup = bench.run_prefix_warmup_level(
                        config,
                        level,
                        source,
                        warmed_prompt_variants=set(),
                    )
                    bench.validate_prefix_warmup(config, warmup)
                    if pd_mode == "round-robin":
                        validate_rank_counts(warmup.results, config.data_parallel_size, level)
                    warmup_json = {
                        "mode": "concurrent_one_token_per_dp_rank",
                        "output_tokens_per_request": bench.PREFIX_WARMUP_OUTPUT_TOKENS,
                        "requests": [native._result_json(result) for result in warmup.results],
                    }
                    print(
                        f"[PD_PROGRESS] WARMUP_DONE batch={level} "
                        f"elapsed={time.monotonic() - warmup_start:.1f}s",
                        flush=True,
                    )
                else:
                    warmup_json = {
                        "mode": "disabled",
                        "reason": "load-balance mode measures the first submitted request wave; no APC warm-up is sent",
                        "requests": [],
                    }
                    print(f"[PD_PROGRESS] WARMUP_SKIPPED batch={level} mode=load-balance", flush=True)
                level_record["warmup"] = warmup_json

                # Snapshot after warm-up in dp-rank mode, immediately before the
                # measured wave. In load-balance mode this is the first snapshot.
                print(f"[PD_PROGRESS] MTP_BASELINE_BEGIN batch={level}", flush=True)
                mtp_before = fetch_pd_mtp_metrics_snapshot(
                    d_metrics_urls,
                    num_speculative_tokens=max(1, int(config.mtp_tokens)),
                )
                print(
                    f"[PD_PROGRESS] MTP_BASELINE batch={level} status={mtp_before.get('status')}",
                    flush=True,
                )
                if mtp_before.get("status") != "ok":
                    print(f"PD_MTP_UNAVAILABLE batch={level} reason={mtp_before.get('reason', 'unknown')}", flush=True)

                measure_start = time.monotonic()
                print(
                    f"[PD_PROGRESS] MEASURE_BEGIN batch={level} "
                    f"requests={level * config.data_parallel_size} output={config.output_tokens}",
                    flush=True,
                )
                run = bench.run_level(config, level, source)
                validate_measurement_results(config, level=level, results=run.results)
                if pd_mode == "round-robin":
                    validate_rank_counts(run.results, config.data_parallel_size, level)
                measurement_elapsed = time.monotonic() - measure_start
                # Persist raw request records before any post-measurement metric
                # validation. If a later summary step fails, the completed 32
                # requests remain available in summary.json for diagnosis.
                level_record["requests"] = [
                    pd_result_json(result, mode=pd_mode) for result in run.results
                ]
                level_record["measurement"] = {
                    "status": "completed",
                    "request_count": len(run.results),
                    "elapsed_seconds": measurement_elapsed,
                }
                native._write_json(summary_path, summary)
                print(
                    f"[PD_PROGRESS] MEASURE_DONE batch={level} completed={len(run.results)} "
                    f"elapsed={measurement_elapsed:.1f}s",
                    flush=True,
                )

                print(f"[PD_PROGRESS] MTP_FINAL_BEGIN batch={level}", flush=True)
                time.sleep(native.MTP_METRICS_SETTLE_SECONDS)
                mtp_after = fetch_pd_mtp_metrics_snapshot(
                    d_metrics_urls,
                    num_speculative_tokens=max(1, int(config.mtp_tokens)),
                )
                print(f"[PD_PROGRESS] MODE_VALIDATION_BEGIN batch={level} mode={pd_mode}", flush=True)
                if pd_mode == "load-balance":
                    # Load Balance has no APC warm-up/replay wave. Do not run
                    # cached_tokens hit validation and, critically, do not call
                    # Native APC's all-requests-active common-window validator.
                    # Its TPOT is pooled from each request's own steady-state
                    # interval, so staggered Decode lifetimes remain measurable.
                    cache_validation = {
                        "status": "not_applicable",
                        "reason": "load-balance mode has no APC warm-up/replay or cache-hit requirement",
                    }
                    tpot = summarize_load_balance_steady_tpot(
                        run.results,
                        decode_warmup_tokens=decode_warmup_tokens,
                    )
                    tpot_validation = {
                        "status": "passed",
                        "policy": "per_request_steady_state_no_apc_common_window",
                        "apc_common_window_required": False,
                        "requests": len(run.results),
                    }
                elif pd_mode == "round-robin":
                    # Round Robin is the controlled APC experiment: each D rank
                    # has a warmed prompt replayed to the same endpoint. Both
                    # strict cache-hit validation and the all-request common
                    # Decode window are mandatory for a valid TPOT result.
                    cache_validation = native.validate_native_apc_hits(
                        config,
                        level=level,
                        results=run.results,
                        max_uncached_tokens=max_uncached_tokens,
                    )
                    cache_validation["status"] = "passed"
                    tpot = native.summarize_steady_tpot(
                        run.results,
                        decode_warmup_tokens=decode_warmup_tokens,
                    )
                    tpot["window_scope"] = "all_requests_common"
                    tpot["apc_common_window_required"] = True
                    tpot_validation = {
                        "status": "passed",
                        "policy": "strict_apc_cache_hit_and_all_requests_common_decode_window",
                        "apc_common_window_required": True,
                        "common_window_ms": tpot["common_window_ms"],
                    }
                else:  # legacy dp-rank mode retains the original strict Native APC policy
                    cache_validation = native.validate_native_apc_hits(
                        config,
                        level=level,
                        results=run.results,
                        max_uncached_tokens=max_uncached_tokens,
                    )
                    cache_validation["status"] = "passed"
                    tpot = native.summarize_steady_tpot(
                        run.results,
                        decode_warmup_tokens=decode_warmup_tokens,
                    )
                    tpot["window_scope"] = "all_requests_common"
                    tpot["apc_common_window_required"] = True
                    tpot_validation = {
                        "status": "passed",
                        "policy": "legacy_dp_rank_strict_apc_common_window",
                        "apc_common_window_required": True,
                        "common_window_ms": tpot["common_window_ms"],
                    }

                cache_observation = summarize_cache_observations(
                    run.results, bench.benchmark_prompt_tokens(config)
                )
                if pd_mode == "load-balance":
                    throughput = summarize_load_balance_ttft_and_decode_tps(
                        run.results,
                        batch_size_per_logical_lane=level,
                        logical_lane_count=config.data_parallel_size,
                        tpot_summary=tpot,
                    )
                else:
                    # Round Robin / legacy DP-rank retain the original
                    # all-DP full-batch client-SSE TPS calculation.
                    throughput = native.summarize_ttft_and_decode_tps(
                        run.results,
                        batch_size_per_dp_rank=level,
                        data_parallel_size=config.data_parallel_size,
                    )
                decode_tps_summary = throughput["decode_tps"]
                tps_fields = decode_tps_summary["tps"]
                if not rank_mode:
                    # Preserve the original schema's per_card_median compatibility
                    # key, but expose its real meaning in load-balance mode. The
                    # LB-specific summarizer already provides a root-level map of
                    # logical-lane emission rates; do not overwrite it with a
                    # nonexistent physical per-DP result.
                    tps_fields["per_logical_lane"] = tps_fields.get("per_card_median")
                    if "per_logical_lane" not in decode_tps_summary:
                        decode_tps_summary["per_logical_lane"] = decode_tps_summary.get("per_dp", {})
                    decode_tps_summary["per_dp_semantics"] = "logical client lanes; not physical DP ranks"
                    tps_fields["per_card_median_semantics"] = (
                        "compatibility alias; this is per logical request lane, "
                        "not physical per-card throughput in load-balance mode"
                    )
                mtp = summarize_pd_mtp_acceptance(
                    mtp_before,
                    mtp_after,
                    num_speculative_tokens=max(1, int(config.mtp_tokens)),
                    expected_dp_size=expected_mtp_engines,
                )
                if mtp.get("status") != "ok":
                    print(f"PD_MTP_UNAVAILABLE batch={level} reason={mtp.get('reason', 'unknown')}", flush=True)

                level_record.update(
                    {
                        "status": "ok",
                        "warmup": warmup_json,
                        "prefix_cache_validation": cache_validation,
                        "prefix_cache_observation": cache_observation,
                        "tpot_validation": tpot_validation,
                        "tpot": tpot,
                        "ttft_and_decode_tps": throughput,
                        "mtp_acceptance": mtp,
                        "mtp_metrics_before": mtp_before,
                        "mtp_metrics_after": mtp_after,
                        "requests": [pd_result_json(result, mode=pd_mode) for result in run.results],
                    }
                )
                decode_tps = throughput["decode_tps"]["tps"]
                lane_label = "C" if rank_mode else "LogicalLane"
                if tpot.get("common_window_ms") is not None:
                    tpot_window_label = (
                        f"APC_common_window_ms={tpot['common_window_ms']:.1f}"
                    )
                else:
                    request_windows = tpot["request_window_ms"]
                    tpot_window_label = (
                        "APC_common_window=not_required "
                        f"request_window_ms_min={request_windows['min']:.1f} "
                        f"request_window_ms_median={request_windows['median']:.1f} "
                        f"request_window_ms_max={request_windows['max']:.1f}"
                    )
                print(
                    f"PD_NATIVE_APC_RESULT mode={pd_mode} batch={level} "
                    f"requests={len(run.results)} "
                    f"APC_cache_validation={cache_validation.get('status', 'unknown')} "
                    f"TPOT_window_scope={tpot.get('window_scope', 'unknown')} "
                    f"cached_tokens_min={cache_validation.get('minimum_cached_tokens_observed', 'unavailable')} "
                    f"TPOT_avg_ms={tpot['avg_ms']:.3f} "
                    f"TPOT_p50_ms={tpot['p50_ms']:.3f} "
                    f"TPOT_p95_ms={tpot['p95_ms']:.3f} "
                    f"TPOT_p99_ms={tpot['p99_ms']:.3f} "
                    f"TTFT_p50_ms={throughput['ttft_ms']['p50']:.3f} "
                    f"TTFT_p99_ms={throughput['ttft_ms']['p99']:.3f} "
                    f"DecodeTPS_G/{lane_label}={decode_tps['global']:.3f}/"
                    f"{decode_tps.get('per_logical_lane', decode_tps['per_card_median']):.3f} "
                    f"{'LogicalLane_P99C_Equivalent' if not rank_mode else 'DecodeTPS_P99C'}="
                    f"{decode_tps['per_card_p99']:.3f} "
                    f"{format_mtp_acceptance(mtp)} "
                    f"MTP_engines={len(mtp.get('engine_label_values', [])) if mtp.get('status') == 'ok' else 'unavailable'} "
                    f"{tpot_window_label} "
                    f"samples={tpot['sampled_token_intervals']}",
                    flush=True,
                )
            except Exception as exc:
                level_record["status"] = "failed"
                level_record["error"] = f"{type(exc).__name__}: {exc}"
                native._write_json(summary_path, summary)
                print(f"PD_NATIVE_APC_PARTIAL_JSON {summary_path}", flush=True)
                print(
                    f"[PD_PROGRESS] LEVEL_FAILED batch={level} "
                    f"elapsed={time.monotonic() - level_start:.1f}s "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
                raise
            native._write_json(summary_path, summary)
            print(
                f"[PD_PROGRESS] LEVEL_DONE batch={level} elapsed={time.monotonic() - level_start:.1f}s",
                flush=True,
            )

        print(f"PD_NATIVE_APC_SUMMARY_JSON {summary_path}", flush=True)
        return summary_path
    finally:
        bench.load_prompt_source = original_load_prompt_source
        bench.headers = original_headers
        bench.completion_payload = original_completion_payload
        bench.scheduler_metrics = original_scheduler_metrics
        builtins.print = original_print


def run_pd_input_output_sweep(args: Any, *, pd_mode: str) -> int:
    """Apply the existing --input/--output .env sweep while retaining PD mode."""
    env_path = Path(bench.__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        raise PDNativeAPCError(f"benchmark .env not found: {env_path}")
    original_text = env_path.read_text(encoding="utf-8")
    values = native.parse_env_text(original_text)
    try:
        alignment = int(values.get("MAX_NUM_BATCHED_TOKENS", "4096"))
        mtp_tokens = int(values.get("MTP_NUM_SPECULATIVE_TOKENS", "3"))
        default_output = int(values.get("A5_BENCH_OUTPUT_TOKENS", "512"))
        expected_input = int(values.get("A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS", "0"))
        current_max_len = int(values.get("MAX_MODEL_LEN", "0"))
    except ValueError as exc:
        raise PDNativeAPCError("token-length settings in .env must be integers") from exc

    if args.input_tokens is not None:
        input_lengths = native.parse_token_lengths(args.input_tokens, option_name="--input")
    else:
        if expected_input <= 0:
            expected_input = ((current_max_len - default_output - mtp_tokens) // alignment) * alignment
        if expected_input <= 0:
            raise PDNativeAPCError("cannot infer prompt length; specify --input")
        input_lengths = (expected_input,)
    output_lengths = (
        native.parse_token_lengths(args.output_tokens, option_name="--output")
        if args.output_tokens is not None
        else (default_output,)
    )
    if args.expected_prompt_tokens is not None:
        raise PDNativeAPCError("do not combine --expected-prompt-tokens with --input/--output")

    cases = [
        (
            input_tokens,
            output_tokens,
            native.derive_client_max_model_len(input_tokens, output_tokens, mtp_tokens, alignment),
        )
        for input_tokens in input_lengths
        for output_tokens in output_lengths
    ]
    wrapper_script = Path(__file__).resolve().with_name("benchmark_native_apc.py")
    child_args = [
        sys.executable,
        str(wrapper_script),
        "--pd-disag",
        "--pd-mode",
        pd_mode,
    ]
    if args.batch_sizes:
        child_args.extend(["--batch-sizes", args.batch_sizes])
    if args.decode_warmup_tokens is not None:
        child_args.extend(["--decode-warmup-tokens", str(args.decode_warmup_tokens)])
    if args.max_uncached_tokens is not None:
        child_args.extend(["--max-uncached-tokens", str(args.max_uncached_tokens)])

    failures = 0
    try:
        for index, (input_tokens, output_tokens, client_max_len) in enumerate(cases, start=1):
            updates = {
                "MAX_MODEL_LEN": client_max_len,
                "A5_BENCH_OUTPUT_TOKENS": output_tokens,
                "A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS": input_tokens,
            }
            env_path.write_text(native.update_env_text(original_text, updates), encoding="utf-8")
            child_env = os.environ.copy()
            child_env.update({key: str(value) for key, value in updates.items()})
            command = child_args + ["--expected-prompt-tokens", str(input_tokens)]
            print(
                f"\nPD_NATIVE_APC_SWEEP_BEGIN {index}/{len(cases)} "
                f"mode={pd_mode} input={input_tokens} output={output_tokens} "
                f"MAX_MODEL_LEN={client_max_len}",
                flush=True,
            )
            result = subprocess.run(command, env=child_env, check=False)
            if result.returncode:
                failures += 1
            print(
                f"PD_NATIVE_APC_SWEEP_END {index}/{len(cases)} exit_code={result.returncode}",
                flush=True,
            )
    finally:
        if not args.keep_env:
            env_path.write_text(original_text, encoding="utf-8")
            print(f"PD_NATIVE_APC_ENV_RESTORED path={env_path}", flush=True)
        else:
            print(f"PD_NATIVE_APC_ENV_KEPT path={env_path}", flush=True)
    return 1 if failures else 0


def parse_pd_args(argv: Sequence[str] | None = None) -> tuple[str, Any]:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pd-disag", action="store_true")
    parser.add_argument("--pd-mode", choices=PD_MODES, default=None)
    pd_args, remaining = parser.parse_known_args(raw)
    if not pd_args.pd_disag:
        raise PDNativeAPCError("PD mode must be explicitly enabled with --pd-disag")
    env = bench.load_dotenv()
    mode = pd_args.pd_mode or env.get("A5_BENCH_PD_MODE", "load-balance").strip()
    if mode not in PD_MODES:
        raise PDNativeAPCError(
            f"A5_BENCH_PD_MODE/--pd-mode must be one of {PD_MODES}, got {mode!r}"
        )
    return mode, native.parse_args(remaining)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        mode, args = parse_pd_args(argv)
        if args.input_tokens is not None or args.output_tokens is not None:
            return run_pd_input_output_sweep(args, pd_mode=mode)

        env = bench.load_dotenv()
        config = bench.load_config()
        levels = native.parse_batch_sizes(args.batch_sizes) if args.batch_sizes else config.levels
        decode_warmup_tokens = (
            args.decode_warmup_tokens
            if args.decode_warmup_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_DECODE_WARMUP_TOKENS", native.DEFAULT_DECODE_WARMUP_TOKENS))
        )
        max_uncached_tokens = (
            args.max_uncached_tokens
            if args.max_uncached_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_MAX_UNCACHED_TOKENS", native.DEFAULT_MAX_UNCACHED_TOKENS))
        )
        expected_prompt_tokens = (
            args.expected_prompt_tokens
            if args.expected_prompt_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS", native.DEFAULT_EXPECTED_PROMPT_TOKENS))
        )
        pd_config = _read_pd_config(env, config)
        run_pd_native_apc_benchmark(
            config,
            levels=levels,
            pd_mode=mode,
            decode_warmup_tokens=decode_warmup_tokens,
            max_uncached_tokens=max_uncached_tokens,
            expected_prompt_tokens=expected_prompt_tokens,
            pd_config=pd_config,
        )
        return 0
    except (bench.TestError, PDNativeAPCError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
