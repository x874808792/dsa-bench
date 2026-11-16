"""Deterministic PD endpoint routing, independent of HTTP arrival/completion order.

Each plan row uses the existing benchmark's (dp_rank, request_index) identity.
The same identity retains its prompt variant across warm-up and measurement.
"""
from __future__ import annotations


def build_round_robin_plan(decode_dp_size: int, batch_size: int) -> list[dict[str, int]]:
    for name, value in (("decode_dp_size", decode_dp_size), ("batch_size", batch_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return [
        {"request_index": i, "request_index_per_rank": i // decode_dp_size,
         "prefill_rank": 0, "decode_rank": i % decode_dp_size}
        for i in range(decode_dp_size * batch_size)
    ]


def route_headers(headers: dict[str, str], dp_rank: int | None,
                  decode_dp_size: int) -> dict[str, str]:
    result = {key: value for key, value in headers.items()
              if key.lower() not in {"x-data-parallel-rank", "x-pd-prefill-rank", "x-pd-decode-rank"}}
    # Model readiness/tokenizer calls can legitimately have no rank.
    if dp_rank is None:
        return result
    if type(dp_rank) is not int or not 0 <= dp_rank < decode_dp_size:
        raise ValueError(f"Invalid Decode rank {dp_rank!r} for D={decode_dp_size}")
    result["X-PD-Prefill-Rank"] = "0"
    result["X-PD-Decode-Rank"] = str(dp_rank)
    return result


def validate_proxy_contract(contract: dict, decode_dp_size: int, *,
                            prefill_url: str | None = None,
                            decode_urls: tuple[str, ...] | None = None) -> None:
    if (contract.get("version") != 1 or contract.get("policy") != "explicit-endpoint-rank"
            or contract.get("backend_rank_headers") is not False):
        raise ValueError("Proxy lacks explicit endpoint rank protocol v1; install the supplied proxy")
    for name, count in (("prefill", 1), ("decode", decode_dp_size)):
        rows = contract.get(name)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"Proxy {name} endpoint count must equal {count}")
        endpoints = []
        for rank, row in enumerate(rows):
            if (row.get("rank") != rank or row.get("available") is not True
                    or not isinstance(row.get("endpoint"), str) or not row["endpoint"]):
                raise ValueError(f"Proxy {name} rank {rank} missing/unavailable")
            endpoints.append(row["endpoint"])
        if len(set(endpoints)) != len(endpoints):
            raise ValueError(f"Duplicate {name} endpoint mapping")
    # Metrics/tokenizer URLs must refer to the selected backend set. Aliases
    # deliberately fail closed: use the proxy's host spelling in the .env.
    from urllib.parse import urlsplit
    if prefill_url is not None and urlsplit(prefill_url).netloc != contract["prefill"][0]["endpoint"]:
        raise ValueError("P tokenizer URL does not match proxy P0 endpoint")
    if decode_urls is not None:
        actual = {urlsplit(url).netloc for url in decode_urls}
        expected = {row["endpoint"] for row in contract["decode"]}
        if actual != expected or len(decode_urls) != decode_dp_size:
            raise ValueError("D metrics URLs must list each routed D endpoint exactly once")


def validate_rank_counts(results, decode_dp_size: int, batch_size: int) -> None:
    """Reject partial/unbalanced request matrices before publishing metrics."""
    from collections import Counter
    ranks = [result.dp_rank for result in results]
    if any(type(rank) is not int for rank in ranks):
        raise ValueError('Invalid Decode rank in request results')
    expected = {rank: batch_size for rank in range(decode_dp_size)}
    actual = dict(Counter(ranks))
    if actual != expected:
        raise ValueError(f'Unbalanced Decode results: expected={expected}, actual={actual}')
