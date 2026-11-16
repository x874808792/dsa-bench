#!/usr/bin/env python3
"""Measure steady-state client-observed Decode TPOT with native vLLM APC.

This is an additive runner for the existing scripts/benchmark.py. It reuses
that module's prompt construction, one-token concurrent warm-up, SSE parser,
request barrier, and concurrent measurement implementation. It deliberately
avoids the DSA/KVAF-specific APC capability probe and catalog-capacity checks.

The measured TPOT is a client-SSE steady-state metric, not proof of per-step
NPU execution time. Use worker-side traces/telemetry if strict DecodeOnly-step
proof is required.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

# When launched as `python scripts/benchmark_native_apc.py`, the script folder
# is already on sys.path and the existing benchmark module is importable.
import benchmark as bench  # type: ignore  # noqa: E402

DEFAULT_EXPECTED_PROMPT_TOKENS = 131_072
DEFAULT_DECODE_WARMUP_TOKENS = 8
DEFAULT_MAX_UNCACHED_TOKENS = 512
DEFAULT_MTP_METRICS_TIMEOUT_SECONDS = 5.0
MTP_METRICS_SETTLE_SECONDS = 0.5

# Names used by the vLLM-Ascend v0.30.0rc2 spec_decode_metrics.py helper.
# The *_total aliases also support Prometheus exposition variants in newer builds.
MTP_DRAFT_STEP_METRICS = {
    "vllm:spec_decode_num_drafts",
    "vllm:spec_decode_num_drafts_total",
}
MTP_DRAFT_TOKEN_METRICS = {
    "vllm:spec_decode_num_draft_tokens",
    "vllm:spec_decode_num_draft_tokens_total",
}
MTP_ACCEPTED_TOKEN_METRICS = {
    "vllm:spec_decode_num_accepted_tokens",
    "vllm:spec_decode_num_accepted_tokens_total",
}
MTP_ACCEPTED_PER_POSITION_METRICS = {
    "vllm:spec_decode_num_accepted_tokens_per_pos",
    "vllm:spec_decode_num_accepted_tokens_per_pos_total",
}


class NativeAPCError(bench.TestError):
    """The native-APC test preconditions or measurement were not satisfied."""


def parse_batch_sizes(raw: str) -> tuple[int, ...]:
    """Parse a batch-size sweep, accepting ASCII or Chinese comma separators.

    The user-specified order is preserved, so both ``1,2`` and ``2,1`` are
    valid. Duplicate, empty, non-integer, and non-positive entries are rejected.
    """
    normalized = raw.replace("，", ",").replace("、", ",")
    parts = [part.strip() for part in normalized.split(",")]
    if not parts or any(not part for part in parts):
        raise NativeAPCError(
            "batch sizes must be a comma-separated list of unique positive integers, "
            "for example --batch-sizes 1,2"
        )
    try:
        levels = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise NativeAPCError(
            "batch sizes must be a comma-separated list of unique positive integers, "
            "for example --batch-sizes 1,2"
        ) from exc
    if any(level <= 0 for level in levels):
        raise NativeAPCError("batch sizes must all be positive integers")
    if len(set(levels)) != len(levels):
        raise NativeAPCError("batch sizes must be unique; duplicate values are not allowed")
    return levels


def parse_token_lengths(raw: str, *, option_name: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive token lengths, preserving order."""
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise NativeAPCError(f"{option_name} must be a comma-separated list of positive integers")
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise NativeAPCError(
            f"{option_name} must be a comma-separated list of positive integers"
        ) from exc
    if any(value <= 0 for value in values):
        raise NativeAPCError(f"{option_name} values must all be positive")
    if len(set(values)) != len(values):
        raise NativeAPCError(f"{option_name} values must not contain duplicates")
    return values


def derive_client_max_model_len(
    input_tokens: int,
    output_tokens: int,
    mtp_tokens: int,
    alignment_tokens: int,
) -> int:
    """Derive MAX_MODEL_LEN so benchmark prompt alignment resolves to input_tokens.

    The existing benchmark computes the prompt length as:
        floor((MAX_MODEL_LEN - output_tokens - mtp_tokens) / alignment) * alignment
    Therefore, for an input length aligned to MAX_NUM_BATCHED_TOKENS, setting
    MAX_MODEL_LEN=input+output+mtp yields that exact prompt length.
    """
    if input_tokens <= 0 or output_tokens <= 0:
        raise NativeAPCError("input and output token counts must be positive")
    if mtp_tokens < 0:
        raise NativeAPCError("MTP token count cannot be negative")
    if alignment_tokens <= 0:
        raise NativeAPCError("MAX_NUM_BATCHED_TOKENS must be positive")
    if input_tokens % alignment_tokens != 0:
        raise NativeAPCError(
            f"input length {input_tokens} must be a multiple of MAX_NUM_BATCHED_TOKENS "
            f"({alignment_tokens}) because the benchmark aligns prompt lengths to that value"
        )
    return input_tokens + output_tokens + mtp_tokens


def parse_env_text(text: str) -> dict[str, str]:
    """Read simple KEY=value entries without altering the original .env text."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        values[key] = value
    return values


def update_env_text(text: str, updates: dict[str, str | int]) -> str:
    """Update selected .env keys while preserving unrelated lines and comments."""
    assignment = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
    lines = text.splitlines(keepends=True)
    found: set[str] = set()
    output: list[str] = []
    for line in lines:
        match = assignment.match(line)
        key = match.group(1) if match else None
        if key in updates:
            newline = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            output.append(f"{key}={updates[key]}{newline}")
            found.add(key)
        else:
            output.append(line)
    for key, value in updates.items():
        if key not in found:
            if output and not output[-1].endswith(("\n", "\r")):
                output[-1] += "\n"
            output.append(f"{key}={value}\n")
    return "".join(output)


def _benchmark_env_path() -> Path:
    # benchmark.py lives in <repo>/scripts/, and its configuration is read from
    # <repo>/.env. Use the imported module location so cwd does not matter.
    return Path(bench.__file__).resolve().parent.parent / ".env"


def run_input_output_sweep(args: argparse.Namespace) -> int:
    """Temporarily update .env and run one fresh process per input/output pair."""
    env_path = _benchmark_env_path()
    if not env_path.is_file():
        raise NativeAPCError(f"benchmark .env not found: {env_path}")
    original_text = env_path.read_text(encoding="utf-8")
    values = parse_env_text(original_text)

    try:
        alignment = int(values.get("MAX_NUM_BATCHED_TOKENS", "4096"))
        mtp_tokens = int(values.get("MTP_NUM_SPECULATIVE_TOKENS", "3"))
        default_output = int(values.get("A5_BENCH_OUTPUT_TOKENS", "512"))
        expected_input = int(values.get("A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS", "0"))
        current_max_len = int(values.get("MAX_MODEL_LEN", "0"))
    except ValueError as exc:
        raise NativeAPCError(
            "MAX_NUM_BATCHED_TOKENS, MTP_NUM_SPECULATIVE_TOKENS, "
            "A5_BENCH_OUTPUT_TOKENS, MAX_MODEL_LEN and expected prompt tokens must be integers"
        ) from exc

    if args.input_tokens is not None:
        input_lengths = parse_token_lengths(args.input_tokens, option_name="--input")
    else:
        if expected_input <= 0:
            expected_input = ((current_max_len - default_output - mtp_tokens) // alignment) * alignment
        if expected_input <= 0:
            raise NativeAPCError(
                "cannot infer the current input length; specify --input or set "
                "A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS in .env"
            )
        input_lengths = (expected_input,)

    output_lengths = (
        parse_token_lengths(args.output_tokens, option_name="--output")
        if args.output_tokens is not None
        else (default_output,)
    )
    if args.expected_prompt_tokens is not None:
        raise NativeAPCError(
            "do not combine --expected-prompt-tokens with --input/--output; "
            "the expected prompt length is derived automatically from --input"
        )

    cases: list[tuple[int, int, int]] = []
    for input_tokens in input_lengths:
        for output_tokens in output_lengths:
            client_max_len = derive_client_max_model_len(
                input_tokens, output_tokens, mtp_tokens, alignment
            )
            cases.append((input_tokens, output_tokens, client_max_len))

    child_args = [sys.executable, str(Path(__file__).resolve())]
    if args.batch_sizes:
        child_args.extend(["--batch-sizes", args.batch_sizes])
    if args.decode_warmup_tokens is not None:
        child_args.extend(["--decode-warmup-tokens", str(args.decode_warmup_tokens)])
    if args.max_uncached_tokens is not None:
        child_args.extend(["--max-uncached-tokens", str(args.max_uncached_tokens)])

    failures = 0
    keep_env = bool(args.keep_env)
    try:
        for index, (input_tokens, output_tokens, client_max_len) in enumerate(cases, start=1):
            updates: dict[str, str | int] = {
                "MAX_MODEL_LEN": client_max_len,
                "A5_BENCH_OUTPUT_TOKENS": output_tokens,
                "A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS": input_tokens,
            }
            env_path.write_text(update_env_text(original_text, updates), encoding="utf-8")
            child_env = os.environ.copy()
            child_env.update({key: str(value) for key, value in updates.items()})
            command = child_args + ["--expected-prompt-tokens", str(input_tokens)]
            print(
                f"\nNATIVE_APC_SWEEP_CASE_BEGIN index={index}/{len(cases)} "
                f"input={input_tokens} output={output_tokens} "
                f"client_MAX_MODEL_LEN={client_max_len} alignment={alignment} mtp={mtp_tokens}",
                flush=True,
            )
            completed = subprocess.run(command, env=child_env, check=False)
            print(
                f"NATIVE_APC_SWEEP_CASE_END index={index}/{len(cases)} "
                f"input={input_tokens} output={output_tokens} exit_code={completed.returncode}",
                flush=True,
            )
            if completed.returncode != 0:
                failures += 1
    finally:
        if not keep_env:
            env_path.write_text(original_text, encoding="utf-8")
            print(f"NATIVE_APC_ENV_RESTORED path={env_path}", flush=True)
        else:
            print(f"NATIVE_APC_ENV_KEPT path={env_path}", flush=True)

    return 1 if failures else 0


def validate_native_apc_config(
    config: bench.ServiceConfig,
    *,
    expected_prompt_tokens: int,
    decode_warmup_tokens: int,
    max_uncached_tokens: int,
) -> bench.ServiceConfig:
    """Reject configurations that would invalidate the intended experiment."""
    if config.prompt_jsonl is not None:
        raise NativeAPCError(
            "native APC mode requires synthetic prompts; unset A5_BENCH_PROMPTS_JSONL "
            "because the current JSONL mode intentionally reuses one prompt"
        )
    if config.repeat_prompt_per_card:
        raise NativeAPCError(
            "set A5_BENCH_REPEAT_PROMPT_PER_CARD=false so requests within a DP rank "
            "have distinct prompt prefixes"
        )
    if config.prompt_variant_stride < max(config.levels):
        raise NativeAPCError(
            "A5_BENCH_PROMPT_VARIANT_STRIDE must be at least the largest batch size"
        )
    if decode_warmup_tokens < 1:
        raise NativeAPCError("decode warm-up token count must be >= 1")
    if config.output_tokens <= decode_warmup_tokens + 1:
        raise NativeAPCError(
            "A5_BENCH_OUTPUT_TOKENS must exceed decode warm-up tokens by at least 2"
        )
    if max_uncached_tokens < 0:
        raise NativeAPCError("max uncached tokens must be >= 0")

    # Disable only the existing benchmark's DSA-specific staged-verification
    # contract. We perform a native-APC-specific per-request cache-hit check below.
    native_config = replace(
        config,
        staged_prefix_warmup=False,
        prefix_cache_verification=bench.PREFIX_CACHE_VERIFICATION_BEST_EFFORT,
    )
    bench.verify_config(native_config)
    actual_prompt_tokens = bench.benchmark_prompt_tokens(native_config)
    if expected_prompt_tokens > 0 and actual_prompt_tokens != expected_prompt_tokens:
        raise NativeAPCError(
            f"configured prompt length is {actual_prompt_tokens}, expected "
            f"{expected_prompt_tokens}; align MAX_MODEL_LEN, MAX_NUM_BATCHED_TOKENS, "
            "A5_BENCH_OUTPUT_TOKENS and MTP_NUM_SPECULATIVE_TOKENS"
        )
    if max_uncached_tokens >= actual_prompt_tokens:
        raise NativeAPCError(
            f"max uncached tokens ({max_uncached_tokens}) must be smaller than "
            f"prompt length ({actual_prompt_tokens})"
        )
    return native_config


def validate_unique_prompt_variants(
    config: bench.ServiceConfig,
    source: bench.PromptSource,
    levels: Sequence[int],
) -> None:
    """Prove each request has a distinct synthetic prefix signature per DP rank.

    benchmark.build_prompt() encodes the variant in the first 17 token IDs.
    Distinct signatures make the first APC block hash differ; because vLLM's
    block hashes chain through prior blocks, subsequent prefix blocks differ too.
    """
    prompt_tokens = bench.benchmark_prompt_tokens(config)
    signature_length = bench.PROMPT_VARIANT_SIGNATURE_BITS + 1
    for dp_rank in range(config.data_parallel_size):
        signatures: dict[tuple[int, ...], int] = {}
        for level in levels:
            for request_index in range(level):
                variant = bench.benchmark_prompt_variant(
                    config, dp_rank=dp_rank, request_index=request_index
                )
                prompt = bench.build_prompt(
                    config,
                    source,
                    prompt_tokens=prompt_tokens,
                    variant=variant,
                    use_dataset=False,
                )
                signature = tuple(prompt[:signature_length])
                previous_variant = signatures.get(signature)
                if previous_variant is not None and previous_variant != variant:
                    raise NativeAPCError(
                        f"prompt signature collision on DP{dp_rank}: variants "
                        f"{previous_variant} and {variant}"
                    )
                signatures[signature] = variant
                # Rebuild once to guard against accidental non-determinism in
                # future edits to build_prompt(). Warm-up and measurement use
                # the same variant and therefore must get identical token IDs.
                rebuilt = bench.build_prompt(
                    config,
                    source,
                    prompt_tokens=prompt_tokens,
                    variant=variant,
                    use_dataset=False,
                )
                if prompt != rebuilt:
                    raise NativeAPCError(
                        f"prompt variant {variant} is not deterministic on DP{dp_rank}"
                    )


def validate_native_apc_hits(
    config: bench.ServiceConfig,
    *,
    level: int,
    results: Sequence[Any],
    max_uncached_tokens: int,
) -> dict[str, int]:
    """Fail closed unless every measured request reports a near-complete APC hit."""
    prompt_tokens = bench.benchmark_prompt_tokens(config)
    minimum_cached_tokens = prompt_tokens - max_uncached_tokens
    expected_requests = level * config.data_parallel_size
    if len(results) != expected_requests:
        raise NativeAPCError(
            f"level {level}: expected {expected_requests} measured requests, got {len(results)}"
        )

    failures: list[str] = []
    cached_values: list[int] = []
    for result in results:
        stream_tokens = sum(count for _, count in result.stream_token_events)
        if result.status != "ok":
            failures.append(f"{result.case_id}: status={result.status} error={result.error!r}")
            continue
        if result.prompt_tokens != prompt_tokens:
            failures.append(
                f"{result.case_id}: prompt_tokens={result.prompt_tokens}, expected={prompt_tokens}"
            )
        if result.completion_tokens != config.output_tokens or stream_tokens != config.output_tokens:
            failures.append(
                f"{result.case_id}: completion usage/stream={result.completion_tokens}/{stream_tokens}, "
                f"expected={config.output_tokens}"
            )
        if result.cached_tokens is None or result.prefix_cache_telemetry_error:
            failures.append(
                f"{result.case_id}: cached_tokens telemetry missing/invalid: "
                f"{result.prefix_cache_telemetry_error or 'field not returned'}"
            )
            continue
        if result.cached_tokens < minimum_cached_tokens:
            failures.append(
                f"{result.case_id}: cached_tokens={result.cached_tokens}, "
                f"required>={minimum_cached_tokens}"
            )
        elif result.cached_tokens > prompt_tokens:
            failures.append(
                f"{result.case_id}: cached_tokens={result.cached_tokens} exceeds "
                f"prompt_tokens={prompt_tokens}"
            )
        cached_values.append(result.cached_tokens)

    if failures:
        details = "; ".join(failures[:12])
        raise NativeAPCError(
            f"native APC validation failed at batch={level}; no TPOT result should be "
            f"accepted. {details}"
        )
    return {
        "requests": len(results),
        "minimum_cached_tokens_required": minimum_cached_tokens,
        "minimum_cached_tokens_observed": min(cached_values),
        "maximum_cached_tokens_observed": max(cached_values),
    }


def summarize_steady_tpot(
    results: Sequence[Any], *, decode_warmup_tokens: int
) -> dict[str, float | int]:
    """Compute client-SSE TPOT in the common window after all rows emit N tokens."""
    if not results:
        raise NativeAPCError("cannot summarize an empty request batch")

    threshold_times: list[float] = []
    last_times: list[float] = []
    absolute_events: dict[str, list[tuple[float, int]]] = {}
    for result in results:
        events = [
            (result.started_at + offset_ms / 1000.0, token_count)
            for offset_ms, token_count in result.stream_token_events
        ]
        if not events:
            raise NativeAPCError(f"{result.case_id}: no output-token events")
        emitted = 0
        threshold_time: float | None = None
        for timestamp, count in events:
            emitted += count
            if threshold_time is None and emitted >= decode_warmup_tokens:
                threshold_time = timestamp
        if threshold_time is None:
            raise NativeAPCError(
                f"{result.case_id}: emitted fewer than {decode_warmup_tokens} tokens"
            )
        threshold_times.append(threshold_time)
        last_times.append(events[-1][0])
        absolute_events[result.case_id] = events

    # All requests must have passed their per-request decode warm-up before the
    # measured common window starts; stop before the first request completes.
    window_start = max(threshold_times)
    window_end = min(last_times)
    window_ms = (window_end - window_start) * 1000.0
    if window_ms <= 0:
        raise NativeAPCError(
            "no common all-requests-active Decode window after warm-up; increase output length "
            "or reduce decode warm-up tokens"
        )

    samples_ms: list[float] = []
    for result in results:
        events = absolute_events[result.case_id]
        for previous, current in zip(events, events[1:]):
            previous_at, _previous_count = previous
            current_at, current_count = current
            if (
                previous_at >= window_start
                and current_at <= window_end
                and current_at > previous_at
                and current_count > 0
            ):
                per_token_ms = (current_at - previous_at) * 1000.0 / current_count
                samples_ms.extend([per_token_ms] * current_count)

    if not samples_ms:
        raise NativeAPCError(
            "common Decode window contained no measurable SSE token intervals"
        )
    return {
        "metric": "client_sse_steady_state_tpot",
        # Arithmetic mean over exactly the same per-token samples used by
        # p50/p95/p99. SSE events carrying multiple tokens are already expanded
        # into one equal-weight sample per token above.
        "avg_ms": statistics.mean(samples_ms),
        "p50_ms": statistics.median(samples_ms),
        "p95_ms": bench.percentile(samples_ms, 0.95),
        "p99_ms": bench.percentile(samples_ms, 0.99),
        "sampled_token_intervals": len(samples_ms),
        "common_window_ms": window_ms,
        "decode_warmup_tokens_per_request": decode_warmup_tokens,
    }



_PROMETHEUS_SAMPLE_RE = re.compile(
    r"^\s*([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)"
    r"(?:\s+\d+)?\s*$"
)
_PROMETHEUS_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\\\.|[^"\\\\])*)"')


def _parse_prometheus_labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    labels: dict[str, str] = {}
    for match in _PROMETHEUS_LABEL_RE.finditer(raw):
        value = match.group(2)
        value = value.replace(r"\\n", "\n").replace(r'\"', '"').replace(r"\\\\", "\\")
        labels[match.group(1)] = value
    return labels


def parse_mtp_metrics_text(text: str, num_speculative_tokens: int) -> dict[str, Any]:
    """Parse vLLM Prometheus counters needed for MTP acceptance statistics.

    The v0.30.0rc2 Ascend helper counts `vllm:spec_decode_num_drafts` and
    `vllm:spec_decode_num_accepted_tokens_per_pos`, summing samples across
    engines. This parser intentionally uses the same metric semantics.
    """
    if num_speculative_tokens < 1:
        return {
            "status": "unavailable",
            "reason": "MTP speculative-token count is less than 1",
        }

    draft_steps = 0.0
    draft_tokens = 0.0
    accepted_tokens = 0.0
    accepted_per_position = [0.0] * num_speculative_tokens
    found = {
        "draft_steps": False,
        "draft_tokens": False,
        "accepted_tokens": False,
        "accepted_per_position": False,
    }
    positions_seen: set[int] = set()
    engines_seen: set[str] = set()

    for line in text.splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_RE.match(line)
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        if not (value >= 0.0 and value < float("inf")):
            continue
        labels = _parse_prometheus_labels(raw_labels)
        is_mtp_metric = name in (
            MTP_DRAFT_STEP_METRICS
            | MTP_DRAFT_TOKEN_METRICS
            | MTP_ACCEPTED_TOKEN_METRICS
            | MTP_ACCEPTED_PER_POSITION_METRICS
        )
        if is_mtp_metric and "engine" in labels:
            engines_seen.add(labels["engine"])

        if name in MTP_DRAFT_STEP_METRICS:
            draft_steps += value
            found["draft_steps"] = True
        elif name in MTP_DRAFT_TOKEN_METRICS:
            draft_tokens += value
            found["draft_tokens"] = True
        elif name in MTP_ACCEPTED_TOKEN_METRICS:
            accepted_tokens += value
            found["accepted_tokens"] = True
        elif name in MTP_ACCEPTED_PER_POSITION_METRICS:
            try:
                position = int(labels["position"])
            except (KeyError, ValueError):
                continue
            if 0 <= position < num_speculative_tokens:
                accepted_per_position[position] += value
                positions_seen.add(position)
                found["accepted_per_position"] = True

    return {
        "status": "ok" if found["draft_steps"] or any(found.values()) else "unavailable",
        "reason": "" if any(found.values()) else "no recognized vLLM speculative-decoding counters found in /metrics",
        "draft_steps": draft_steps,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "accepted_tokens_per_position": accepted_per_position,
        "positions_seen": sorted(positions_seen),
        "engine_label_values": sorted(engines_seen),
        "metrics_found": found,
    }


def _metrics_url(base_url: str) -> str:
    """Build the server metrics URL from the benchmark's OpenAI API base URL."""
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    path = f"{path}/metrics" if path else "/metrics"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def fetch_mtp_metrics_snapshot(
    base_url: str, *, num_speculative_tokens: int, timeout_seconds: float = DEFAULT_MTP_METRICS_TIMEOUT_SECONDS
) -> dict[str, Any]:
    """Fetch and parse a non-fatal snapshot of the serving endpoint's /metrics."""
    url = _metrics_url(base_url)
    try:
        request = urllib.request.Request(url, headers={"Accept": "text/plain; version=0.0.4, text/plain"})
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return {
            "status": "unavailable",
            "reason": f"cannot fetch {url}: {type(exc).__name__}: {exc}",
            "url": url,
        }
    snapshot = parse_mtp_metrics_text(text, num_speculative_tokens)
    snapshot["url"] = url
    if not snapshot.get("metrics_found", {}).get("draft_steps"):
        snapshot["status"] = "unavailable"
        snapshot["reason"] = (
            "vllm:spec_decode_num_drafts counter not found at /metrics; "
            "MTP acceptance cannot be calculated from this endpoint"
        )
    if not snapshot.get("metrics_found", {}).get("accepted_per_position"):
        snapshot["status"] = "unavailable"
        snapshot["reason"] = (
            "vllm:spec_decode_num_accepted_tokens_per_pos counter not found at /metrics; "
            "per-position MTP acceptance cannot be calculated from this endpoint"
        )
    return snapshot


def summarize_mtp_acceptance(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    num_speculative_tokens: int,
    expected_dp_size: int | None = None,
) -> dict[str, Any]:
    """Compute counter deltas for the measured request wave, excluding warm-up.

    `mtp_acceptance_rate_pct` is accepted draft tokens / proposed draft tokens
    when both counters are exposed. Per-position rates follow the official
    vLLM-Ascend RC2 helper: accepted tokens at a position / number of draft steps.
    """
    if before.get("status") != "ok":
        return {"status": "unavailable", "reason": f"baseline metrics unavailable: {before.get('reason', 'unknown')}"}
    if after.get("status") != "ok":
        return {"status": "unavailable", "reason": f"final metrics unavailable: {after.get('reason', 'unknown')}"}

    before_found = before.get("metrics_found", {})
    after_found = after.get("metrics_found", {})
    if not before_found.get("draft_steps") or not after_found.get("draft_steps"):
        return {"status": "unavailable", "reason": "draft-step counter missing from baseline or final snapshot"}
    if not before_found.get("accepted_per_position") or not after_found.get("accepted_per_position"):
        return {"status": "unavailable", "reason": "per-position accepted-token counter missing from baseline or final snapshot"}

    draft_steps_delta = after["draft_steps"] - before["draft_steps"]
    if draft_steps_delta < 0:
        return {"status": "unavailable", "reason": "draft-step counter decreased; metrics may have reset during measurement"}
    accepted_before = before["accepted_tokens_per_position"]
    accepted_after = after["accepted_tokens_per_position"]
    accepted_delta = [accepted_after[i] - accepted_before[i] for i in range(num_speculative_tokens)]
    if any(value < 0 for value in accepted_delta):
        return {"status": "unavailable", "reason": "accepted-token counter decreased; metrics may have reset during measurement"}
    if draft_steps_delta <= 0:
        return {
            "status": "unavailable",
            "reason": "no speculative draft steps were recorded during the measured request wave",
            "draft_steps": int(round(draft_steps_delta)),
        }

    position_rates = [value / draft_steps_delta for value in accepted_delta]
    accepted_draft_tokens_delta: float | None = None
    if before_found.get("accepted_tokens") and after_found.get("accepted_tokens"):
        accepted_draft_tokens_delta = after["accepted_tokens"] - before["accepted_tokens"]
    elif before_found.get("accepted_per_position") and after_found.get("accepted_per_position"):
        accepted_draft_tokens_delta = sum(accepted_delta)
    if accepted_draft_tokens_delta is not None and accepted_draft_tokens_delta < 0:
        return {"status": "unavailable", "reason": "accepted-token counter decreased; metrics may have reset during measurement"}

    draft_tokens_delta: float | None = None
    if before_found.get("draft_tokens") and after_found.get("draft_tokens"):
        draft_tokens_delta = after["draft_tokens"] - before["draft_tokens"]
        if draft_tokens_delta < 0:
            return {"status": "unavailable", "reason": "draft-token counter decreased; metrics may have reset during measurement"}

    overall_acceptance_pct = None
    if draft_tokens_delta is not None and draft_tokens_delta > 0 and accepted_draft_tokens_delta is not None:
        overall_acceptance_pct = accepted_draft_tokens_delta / draft_tokens_delta * 100.0

    engines = after.get("engine_label_values", [])
    coverage_verified: bool | None = None
    coverage_note = "The /metrics endpoint's counters were summed; DP-wide coverage is not provable without per-engine labels."
    if engines and expected_dp_size is not None:
        coverage_verified = len(engines) >= expected_dp_size
        if coverage_verified:
            coverage_note = f"Observed {len(engines)} distinct engine label values for expected DP size {expected_dp_size}."
        else:
            coverage_note = (
                f"Only {len(engines)} distinct engine label values were exposed for expected DP size "
                f"{expected_dp_size}; MTP rates may cover only part of the deployment."
            )

    return {
        "status": "ok",
        "metric_source": "Prometheus /metrics counter deltas around the measured wave",
        "draft_steps": int(round(draft_steps_delta)),
        "draft_tokens": None if draft_tokens_delta is None else int(round(draft_tokens_delta)),
        "accepted_draft_tokens": None if accepted_draft_tokens_delta is None else int(round(accepted_draft_tokens_delta)),
        "accepted_tokens_per_position": [int(round(value)) for value in accepted_delta],
        "acceptance_rate_per_position": position_rates,
        "acceptance_rate_per_position_pct": [value * 100.0 for value in position_rates],
        "first_position_acceptance_rate_pct": position_rates[0] * 100.0 if position_rates else None,
        "mean_accepted_draft_tokens_per_step": sum(accepted_delta) / draft_steps_delta,
        "mtp_acceptance_rate_pct": overall_acceptance_pct,
        "configured_speculative_tokens": num_speculative_tokens,
        "engine_label_values": engines,
        "expected_dp_size": expected_dp_size,
        "engine_coverage_verified": coverage_verified,
        "coverage_note": coverage_note,
    }


def _metric_stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise NativeAPCError("cannot summarize an empty metric sample")
    return {
        "mean": statistics.mean(values),
        "p50": statistics.median(values),
        "p90": bench.percentile(values, 0.90),
        "p99": bench.percentile(values, 0.99),
    }


def _client_sse_tpot_distribution(values: Sequence[float]) -> dict[str, float | int]:
    """Match benchmark.py's token-weighted SSE TPOT distribution."""
    if not values:
        raise NativeAPCError("cannot summarize an empty client-SSE TPOT sample")

    return {
        "count": len(values),
        "min": min(values),
        "p50": statistics.median(values),
        "p75": bench.percentile(values, 0.75),
        "p90": bench.percentile(values, 0.90),
        "p99": bench.percentile(values, 0.99),
        "max": max(values),
        # The original benchmark uses statistics.fmean for this field.
        "avg": statistics.fmean(values),
    }


def summarize_original_client_sse_decode_tps(
    results: Sequence[Any],
    *,
    batch_size_per_dp_rank: int,
    data_parallel_size: int,
) -> dict[str, Any]:
    """Reproduce benchmark.py's non-telemetry client-SSE TPS calculation.

    This deliberately uses the original benchmark's all-DP full-batch window:
    from the latest request's first SSE token to the earliest request's last
    SSE token. TPOT samples are token-weighted SSE inter-event intervals fully
    contained in that window. The reported TPS is then derived from the
    resulting TPOT distribution, not from E2E/TTFT or a first-to-last token
    emission span:

        per-card TPS = requested per-card batch * 1000 / TPOT average
        global TPS   = per-card TPS * DP size
        P99C         = requested per-card batch * 1000 / TPOT P99

    This mirrors BenchmarkRunState._client_decode_metrics_unlocked() in the
    original scripts/benchmark.py. It is an SSE approximation, not worker
    step telemetry.
    """
    if not results:
        raise NativeAPCError("cannot summarize Decode TPS for an empty request batch")
    if batch_size_per_dp_rank <= 0:
        raise NativeAPCError("batch_size_per_dp_rank must be positive")
    if data_parallel_size <= 0:
        raise NativeAPCError("data_parallel_size must be positive")

    expected_requests = batch_size_per_dp_rank * data_parallel_size
    if len(results) != expected_requests:
        raise NativeAPCError(
            f"expected {expected_requests} requests "
            f"({data_parallel_size} DP ranks * batch {batch_size_per_dp_rank}), "
            f"got {len(results)}"
        )

    absolute_events: dict[str, list[tuple[float, int]]] = {}
    first_token_times: list[float] = []
    last_token_times: list[float] = []

    for result in results:
        if getattr(result, "status", None) != "ok":
            raise NativeAPCError(
                f"{result.case_id}: cannot calculate client-SSE Decode TPS "
                f"for status={getattr(result, 'status', None)!r}"
            )

        events = [
            (
                float(result.started_at) + float(offset_ms) / 1000.0,
                int(token_count),
            )
            for offset_ms, token_count in result.stream_token_events
        ]
        if len(events) < 2:
            raise NativeAPCError(
                f"{result.case_id}: needs at least two SSE token events "
                "for client-SSE Decode TPS"
            )
        if any(not math.isfinite(at) for at, _ in events):
            raise NativeAPCError(f"{result.case_id}: non-finite SSE event timestamp")

        absolute_events[str(result.case_id)] = events
        first_token_times.append(events[0][0])
        last_token_times.append(events[-1][0])

    # Exact window semantics from the original benchmark's SSE fallback.
    full_batch_start = max(first_token_times)
    full_batch_end = min(last_token_times)
    full_batch_window_ms = (full_batch_end - full_batch_start) * 1000.0
    if full_batch_window_ms <= 0:
        raise NativeAPCError(
            "no positive all-DP full-batch client-SSE window: at least one "
            "request completed before every request entered Decode"
        )

    all_tpot_samples_ms: list[float] = []
    per_dp: dict[str, dict[str, Any]] = {}

    for dp_rank in range(data_parallel_size):
        rank_results = [
            result for result in results if int(result.dp_rank) == dp_rank
        ]
        if len(rank_results) != batch_size_per_dp_rank:
            raise NativeAPCError(
                f"DP{dp_rank} has {len(rank_results)} requests; "
                f"expected {batch_size_per_dp_rank}"
            )

        rank_tpot_samples_ms: list[float] = []
        for result in rank_results:
            events = absolute_events[str(result.case_id)]
            for (previous_at, _previous_count), (current_at, token_count) in zip(
                events, events[1:]
            ):
                if (
                    previous_at < full_batch_start
                    or current_at > full_batch_end
                    or token_count <= 0
                ):
                    continue
                elapsed_ms = (current_at - previous_at) * 1000.0
                if elapsed_ms <= 0.0 or not math.isfinite(elapsed_ms):
                    continue
                # Expand multi-token SSE events into one equal-weight sample
                # per token, matching the original benchmark.
                rank_tpot_samples_ms.extend(
                    [elapsed_ms / token_count] * token_count
                )

        if not rank_tpot_samples_ms:
            raise NativeAPCError(
                f"DP{dp_rank} has no complete SSE token interval inside "
                "the all-DP full-batch window"
            )

        rank_distribution = _client_sse_tpot_distribution(rank_tpot_samples_ms)
        rank_tps_from_avg = (
            batch_size_per_dp_rank * 1000.0 / float(rank_distribution["avg"])
        )
        rank_tps_from_p50 = (
            batch_size_per_dp_rank * 1000.0 / float(rank_distribution["p50"])
        )
        per_dp[str(dp_rank)] = {
            "batch": batch_size_per_dp_rank,
            "sampled_token_ids": len(rank_tpot_samples_ms),
            "tpot_ms": rank_distribution,
            "tps_from_tpot_avg": rank_tps_from_avg,
            "tps_from_tpot_p50": rank_tps_from_p50,
        }
        all_tpot_samples_ms.extend(rank_tpot_samples_ms)

    all_tpot_distribution = _client_sse_tpot_distribution(all_tpot_samples_ms)
    tpot_avg_ms = float(all_tpot_distribution["avg"])
    tpot_p99_ms = float(all_tpot_distribution["p99"])
    if tpot_avg_ms <= 0 or tpot_p99_ms <= 0:
        raise NativeAPCError(
            "client-SSE TPOT average and P99 must both be positive to derive TPS"
        )

    per_card_tps = batch_size_per_dp_rank * 1000.0 / tpot_avg_ms
    global_tps = per_card_tps * data_parallel_size
    per_card_p99_tps = batch_size_per_dp_rank * 1000.0 / tpot_p99_ms

    return {
        "source": "client_sse",
        "finalized": True,
        "batch": {
            "count": len(all_tpot_samples_ms),
            "min": float(batch_size_per_dp_rank),
            "p50": float(batch_size_per_dp_rank),
            "max": float(batch_size_per_dp_rank),
        },
        "tpot_ms": all_tpot_distribution,
        "tps": {
            "global": global_tps,
            # Keep the original benchmark's field name for direct schema
            # comparison. This value is derived from TPOT average, not a
            # statistical median of per-DP TPS values.
            "per_card_median": per_card_tps,
            "per_card_p99": per_card_p99_tps,
        },
        "tps_basis": "requested_per_card * 1000 / tpot_ms.avg",
        "tps_p99_basis": (
            "requested_per_card * 1000 / all-DP token-weighted "
            "SSE-interval tpot_ms.p99"
        ),
        "full_batch_window_ms": full_batch_window_ms,
        "per_dp": per_dp,
        "unavailable_reason": None,
    }


def summarize_ttft_and_decode_tps(
    results: Sequence[Any],
    *,
    batch_size_per_dp_rank: int,
    data_parallel_size: int,
) -> dict[str, Any]:
    """Summarize client-observed TTFT and original-benchmark-compatible TPS."""
    if not results:
        raise NativeAPCError(
            "cannot summarize TTFT/Decode TPS for an empty request batch"
        )

    ttft_values = [
        float(result.ttft_ms)
        for result in results
        if getattr(result, "ttft_ms", None) is not None
    ]
    if len(ttft_values) != len(results):
        raise NativeAPCError(
            "one or more successful requests have no TTFT measurement"
        )

    decode_tps = summarize_original_client_sse_decode_tps(
        results,
        batch_size_per_dp_rank=batch_size_per_dp_rank,
        data_parallel_size=data_parallel_size,
    )

    return {
        "metric_semantics": (
            "client SSE; Decode TPS follows the original benchmark's "
            "non-telemetry full-batch TPOT-derived calculation; "
            "not device-step telemetry"
        ),
        "ttft_ms": _metric_stats(ttft_values),
        "decode_tps": decode_tps,
    }


def _result_json(result: Any) -> dict[str, Any]:
    return {
        "case_id": result.case_id,
        "dp_rank": result.dp_rank,
        "status": result.status,
        "http_status": result.http_status,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cached_tokens": result.cached_tokens,
        "cached_tokens_error": result.prefix_cache_telemetry_error,
        "ttft_ms": result.ttft_ms,
        "total_ms": result.total_ms,
        "decode_duration_ms": (
            float(result.total_ms) - float(result.ttft_ms)
            if result.total_ms is not None and result.ttft_ms is not None
            else None
        ),
        "error": result.error,
        "stream_token_events": result.stream_token_events,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_native_apc_benchmark(
    config: bench.ServiceConfig,
    *,
    levels: Sequence[int],
    decode_warmup_tokens: int,
    max_uncached_tokens: int,
    expected_prompt_tokens: int,
) -> Path:
    """Run one concurrent one-token warm-up wave then one concurrent test wave per level."""
    levels = tuple(levels)
    if not levels or levels != tuple(sorted(set(levels))) or min(levels) <= 0:
        raise NativeAPCError("batch sizes must be strictly increasing positive integers")
    config = replace(config, levels=levels)
    config = validate_native_apc_config(
        config,
        expected_prompt_tokens=expected_prompt_tokens,
        decode_warmup_tokens=decode_warmup_tokens,
        max_uncached_tokens=max_uncached_tokens,
    )
    if max(levels) > config.max_num_seqs:
        raise NativeAPCError(
            f"largest batch={max(levels)} exceeds MAX_NUM_SEQS={config.max_num_seqs}"
        )
    if config.prompt_variant_stride < max(levels):
        raise NativeAPCError(
            "A5_BENCH_PROMPT_VARIANT_STRIDE must be >= largest batch size"
        )

    print(
        "NATIVE_APC_CONFIG "
        f"endpoint={config.base_url} model={config.model} dp_size={config.data_parallel_size} "
        f"levels={levels} prompt_tokens={bench.benchmark_prompt_tokens(config)} "
        f"output_tokens={config.output_tokens} decode_warmup_tokens={decode_warmup_tokens} "
        f"max_uncached_tokens={max_uncached_tokens} "
        "warmup=concurrent_output_1 prefix_cache=native_apc offload=must_be_disabled_on_server "
        "metrics=client_sse_tpot_ttft_decode_tps_mtp_acceptance_if_prometheus_available",
        flush=True,
    )
    print(
        "WARNING: the client cannot prove from HTTP alone that the server has no KV offload "
        "or that every device step is DecodeOnly. Confirm the server launch configuration "
        "and use worker-side traces if strict device-step proof is required.",
        flush=True,
    )

    # Stage 1: wait for serving endpoint.
    phase_start = time.monotonic()
    print("[PROGRESS] WAIT_MODEL_BEGIN", flush=True)
    bench.wait_for_expected_model(config)
    print(
        f"[PROGRESS] WAIT_MODEL_DONE "
        f"elapsed={time.monotonic() - phase_start:.1f}s",
        flush=True,
    )

    # Stage 2: prepare synthetic prompts.
    phase_start = time.monotonic()
    print(
        f"[PROGRESS] PREPARE_PROMPT_BEGIN "
        f"prompt_tokens={bench.benchmark_prompt_tokens(config)} "
        f"dp_size={config.data_parallel_size}",
        flush=True,
    )
    source = bench.load_prompt_source(config)
    if source.uses_dataset:
        raise NativeAPCError("native APC mode does not allow JSONL prompt reuse")
    validate_unique_prompt_variants(config, source, levels)
    print(
        f"[PROGRESS] PREPARE_PROMPT_DONE "
        f"elapsed={time.monotonic() - phase_start:.1f}s",
        flush=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result_dir = Path(bench.__file__).resolve().parent / "result" / f"native-apc-{timestamp}"
    summary_path = result_dir / "summary.json"
    summary: dict[str, Any] = {
        "schema_version": 2,
        "mode": "native_apc_decode_metrics",
        "source_revision": bench.checkout_revision(),
        "created_at": datetime.now().astimezone().isoformat(),
        "endpoint": config.base_url,
        "model": config.model,
        "data_parallel_size": config.data_parallel_size,
        "batch_sizes_per_dp_rank": list(levels),
        "prompt_tokens": bench.benchmark_prompt_tokens(config),
        "output_tokens": config.output_tokens,
        "decode_warmup_tokens": decode_warmup_tokens,
        "max_uncached_tokens": max_uncached_tokens,
        "tpot_semantics": "client SSE steady-state; not worker-step proof",
        "ttft_semantics": "client-observed time from request submission to first SSE token",
        "decode_tps_semantics": "original benchmark non-telemetry client-SSE fallback: per-card TPS = batch * 1000 / all-DP full-batch TPOT average; global TPS = per-card TPS * DP; P99C = batch * 1000 / TPOT P99; not device-step proof",
        "mtp_acceptance_semantics": (
            "Prometheus /metrics counter deltas; position rate = accepted tokens at position / draft steps; "
            "overall rate = accepted draft tokens / proposed draft tokens when both counters are exposed"
        ),
        "levels": [],
    }
    _write_json(summary_path, summary)

    for level in levels:
        level_record: dict[str, Any] = {"batch_size_per_dp_rank": level, "status": "running"}
        summary["levels"].append(level_record)
        _write_json(summary_path, summary)
        level_start = time.monotonic()
        try:
            # An empty warmed set intentionally warms every row for every level,
            # even when an earlier level may have populated some of the same keys.
            phase_start = time.monotonic()
            print(
                f"[PROGRESS] WARMUP_BEGIN "
                f"batch={level} "
                f"requests={level * config.data_parallel_size} "
                f"prompt_tokens={bench.benchmark_prompt_tokens(config)}",
                flush=True,
            )
            warmup = bench.run_prefix_warmup_level(
                config,
                level,
                source,
                warmed_prompt_variants=set(),
            )
            print(
                f"[PROGRESS] WARMUP_DONE "
                f"batch={level} elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )

            phase_start = time.monotonic()
            print(f"[PROGRESS] WARMUP_VALIDATE_BEGIN batch={level}", flush=True)
            bench.validate_prefix_warmup(config, warmup)
            print(
                f"[PROGRESS] WARMUP_VALIDATE_DONE "
                f"batch={level} elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )
            level_record["warmup"] = {
                "mode": "concurrent",
                "output_tokens_per_request": bench.PREFIX_WARMUP_OUTPUT_TOKENS,
                "requests": [_result_json(result) for result in warmup.results],
            }

            # Snapshot after warm-up but immediately before the measured wave so
            # MTP counters exclude the one-token warm-up requests.
            phase_start = time.monotonic()
            print(f"[PROGRESS] MTP_BASELINE_BEGIN batch={level}", flush=True)
            mtp_before = fetch_mtp_metrics_snapshot(
                config.base_url, num_speculative_tokens=max(1, int(config.mtp_tokens))
            )
            print(
                f"[PROGRESS] MTP_BASELINE_DONE batch={level} "
                f"status={mtp_before.get('status')} "
                f"elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )

            phase_start = time.monotonic()
            print(
                f"[PROGRESS] MEASURE_BEGIN batch={level} "
                f"requests={level * config.data_parallel_size} "
                f"output_tokens={config.output_tokens}",
                flush=True,
            )
            run = bench.run_level(config, level, source)
            print(
                f"[PROGRESS] MEASURE_DONE batch={level} "
                f"completed={len(run.results)}/{level * config.data_parallel_size} "
                f"elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )

            # Allow the metrics logger a short moment to publish the final counters.
            phase_start = time.monotonic()
            print(f"[PROGRESS] MTP_FINAL_BEGIN batch={level}", flush=True)
            time.sleep(MTP_METRICS_SETTLE_SECONDS)
            mtp_after = fetch_mtp_metrics_snapshot(
                config.base_url, num_speculative_tokens=max(1, int(config.mtp_tokens))
            )
            print(
                f"[PROGRESS] MTP_FINAL_DONE batch={level} "
                f"status={mtp_after.get('status')} "
                f"elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )

            phase_start = time.monotonic()
            print(f"[PROGRESS] APC_VALIDATE_BEGIN batch={level}", flush=True)
            hit_summary = validate_native_apc_hits(
                config,
                level=level,
                results=run.results,
                max_uncached_tokens=max_uncached_tokens,
            )
            print(
                f"[PROGRESS] APC_VALIDATE_DONE batch={level} "
                f"cached_tokens_min={hit_summary['minimum_cached_tokens_observed']} "
                f"elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )

            phase_start = time.monotonic()
            print(f"[PROGRESS] SUMMARY_BEGIN batch={level}", flush=True)
            tpot = summarize_steady_tpot(
                run.results,
                decode_warmup_tokens=decode_warmup_tokens,
            )
            throughput = summarize_ttft_and_decode_tps(
                run.results,
                batch_size_per_dp_rank=level,
                data_parallel_size=config.data_parallel_size,
            )
            mtp = summarize_mtp_acceptance(
                mtp_before,
                mtp_after,
                num_speculative_tokens=max(1, int(config.mtp_tokens)),
                expected_dp_size=config.data_parallel_size,
            )
            level_record.update(
                {
                    "status": "ok",
                    "prefix_cache_validation": hit_summary,
                    "tpot": tpot,
                    "ttft_and_decode_tps": throughput,
                    "mtp_acceptance": mtp,
                    "mtp_metrics_before": mtp_before,
                    "mtp_metrics_after": mtp_after,
                    "requests": [_result_json(result) for result in run.results],
                }
            )
            ttft_stats = throughput["ttft_ms"]
            decode_tps = throughput["decode_tps"]["tps"]
            global_tps = float(decode_tps["global"])
            per_card_tps = float(decode_tps["per_card_median"])
            per_card_p99_tps = float(decode_tps["per_card_p99"])
            if mtp.get("status") == "ok":
                mtp_text = (
                    f"MTP_accept={mtp['mtp_acceptance_rate_pct']:.2f}%"
                    if mtp.get("mtp_acceptance_rate_pct") is not None
                    else f"MTP_pos0_accept={mtp['first_position_acceptance_rate_pct']:.2f}%"
                )
                if mtp.get("engine_coverage_verified") is False:
                    mtp_text += "(coverage_unverified)"
                elif mtp.get("engine_coverage_verified") is None:
                    mtp_text += "(coverage_unknown)"
            else:
                mtp_text = f"MTP_accept=unavailable reason={mtp.get('reason', 'unknown')}"
            print(
                f"NATIVE_APC_RESULT batch={level} requests={len(run.results)} "
                f"cached_tokens_min={hit_summary['minimum_cached_tokens_observed']} "
                f"TPOT_avg_ms={tpot['avg_ms']:.3f} "
                f"TPOT_p50_ms={tpot['p50_ms']:.3f} TPOT_p95_ms={tpot['p95_ms']:.3f} "
                f"TPOT_p99_ms={tpot['p99_ms']:.3f} "
                f"TTFT_p50_ms={ttft_stats['p50']:.3f} TTFT_p99_ms={ttft_stats['p99']:.3f} "
                f"DecodeTPS_G/C={global_tps:.3f}/{per_card_tps:.3f} "
                f"DecodeTPS_P99C={per_card_p99_tps:.3f} "
                f"{mtp_text} window_ms={tpot['common_window_ms']:.1f} samples={tpot['sampled_token_intervals']}",
                flush=True,
            )
            print(
                f"[PROGRESS] SUMMARY_DONE batch={level} "
                f"elapsed={time.monotonic() - phase_start:.1f}s",
                flush=True,
            )
        except Exception as exc:
            level_record["status"] = "failed"
            level_record["error"] = f"{type(exc).__name__}: {exc}"
            _write_json(summary_path, summary)
            print(
                f"[PROGRESS] LEVEL_FAILED batch={level} "
                f"elapsed={time.monotonic() - level_start:.1f}s "
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )
            raise
        _write_json(summary_path, summary)
        print(
            f"[PROGRESS] LEVEL_DONE batch={level} "
            f"elapsed={time.monotonic() - level_start:.1f}s",
            flush=True,
        )

    print(f"NATIVE_APC_SUMMARY_JSON {summary_path}", flush=True)
    return summary_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-sizes",
        help="comma-separated per-DP batch sizes; defaults to A5_BENCH_CAPACITY_PER_CARD_LEVELS",
    )
    parser.add_argument("--decode-warmup-tokens", type=int, default=None)
    parser.add_argument("--max-uncached-tokens", type=int, default=None)
    parser.add_argument(
        "--expected-prompt-tokens",
        type=int,
        default=None,
        help="expected prompt length for a single run; use 0 to disable the assertion",
    )
    parser.add_argument(
        "--input",
        dest="input_tokens",
        default=None,
        help="comma-separated prompt lengths; runs one test per input length, e.g. 65536,131072",
    )
    parser.add_argument(
        "--output",
        dest="output_tokens",
        default=None,
        help="one output length or comma-separated output lengths, e.g. 1024",
    )
    parser.add_argument(
        "--keep-env",
        action="store_true",
        help="leave .env configured for the last input/output case instead of restoring it",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.input_tokens is not None or args.output_tokens is not None:
            return run_input_output_sweep(args)
        config = bench.load_config()
        env = bench.load_dotenv()
        levels = (
            parse_batch_sizes(args.batch_sizes)
            if args.batch_sizes
            else config.levels
        )
        decode_warmup_tokens = (
            args.decode_warmup_tokens
            if args.decode_warmup_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_DECODE_WARMUP_TOKENS", DEFAULT_DECODE_WARMUP_TOKENS))
        )
        max_uncached_tokens = (
            args.max_uncached_tokens
            if args.max_uncached_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_MAX_UNCACHED_TOKENS", DEFAULT_MAX_UNCACHED_TOKENS))
        )
        expected_prompt_tokens = (
            args.expected_prompt_tokens
            if args.expected_prompt_tokens is not None
            else int(env.get("A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS", DEFAULT_EXPECTED_PROMPT_TOKENS))
        )
        run_native_apc_benchmark(
            config,
            levels=levels,
            decode_warmup_tokens=decode_warmup_tokens,
            max_uncached_tokens=max_uncached_tokens,
            expected_prompt_tokens=expected_prompt_tokens,
        )
        return 0
    except (bench.TestError, NativeAPCError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
