"""Reproducible, self-contained variable-length Native APC request plans."""

import hashlib
import json
import random
from pathlib import Path
from statistics import median

from .data import tokenizer
from . import kvaf_pools, budget_cost as bc


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def rng(seed, purpose, sample_id=None):
    return random.Random(canonical([seed, purpose, sample_id]))


def valid_ids(ids):
    return (
        isinstance(ids, list)
        and bool(ids)
        and all(type(t) is int and t >= 0 for t in ids)
    )


def plan_hash(header, rows):
    digest = hashlib.sha256()
    for obj in (header, *rows):
        digest.update((canonical(obj) + "\n").encode())
    return digest.hexdigest()


def dataset_tokens(c, row, sid, tok):
    ids = row.get("prompt_token_ids", row.get("question"))
    if ids is None:
        text = row.get(c["data"]["text_field"], row.get("text"))
        if not isinstance(text, str):
            raise ValueError(f"{sid}: expected text or token IDs")
        tok = tok or tokenizer(c.get("tokenizer"))
        ids = tok.encode(text, add_special_tokens=False)
    if not valid_ids(ids):
        raise ValueError(f"{sid}: invalid token IDs")
    return ids, tok


def candidates(c, scanned=None):
    """Shuffle file offsets; only materialize token arrays for the sampled prefix."""
    data, test = c["data"], c["test"]
    seen = set()
    tok = None
    with open(data["path"], "rb") as source:
        offsets = []
        while True:
            pos = source.tell()
            line = source.readline()
            if not line:
                break
            if line.strip():
                offsets.append((pos, len(offsets) + 1))
        rng(data["dataset_seed"], "samples").shuffle(offsets)
        for pos, index in offsets:
            source.seek(pos)
            row = json.loads(source.readline())
            sid = row.get("sample_id", f"row-{index}")
            if not isinstance(sid, str) or not sid or sid in seen:
                raise ValueError(f"invalid or duplicate sample_id {sid!r}")
            seen.add(sid)
            ids, tok = dataset_tokens(c, row, sid, tok)
            if scanned is not None:
                bc.observe(scanned, len(ids))
            limits = test["output_range"]
            output = rng(data["dataset_seed"], "output", sid).randint(
                limits["min"], limits["max"]
            )
            if len(ids) + output <= test["max_model_len"]:
                yield dict(
                    sample_id=sid,
                    dataset_row=index,
                    prompt_token_ids=ids,
                    output_tokens=output,
                )


def signature(c):
    role = c["topology"]["mixed"]
    cfg = c["test"].get("kvaf_budget")
    mode = (
        dict(version=4, budget_mode="kvaf_pools", kvaf_budget=cfg)
        if cfg and "layout" in cfg
        else dict(version=3, budget_mode="kvaf_hbm", kvaf_budget=cfg)
        if cfg
        else dict(version=2, rank_token_budget=c["test"]["rank_token_budget"])
    )
    return dict(
        **mode,
        model=c["model"],
        dp=role["dp"],
        tp=role["tp"],
        pp=role["pp"],
        output_range=c["test"]["output_range"],
    )


def write(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as dest:
        for obj in (header, *rows):
            dest.write(canonical(obj) + "\n")


def replay(c, path):
    with Path(path).open(encoding="utf-8") as source:
        header = json.loads(source.readline())
        rows = [json.loads(line) for line in source]
    expected = header.pop("plan_hash")
    if plan_hash(header, rows) != expected:
        raise ValueError("replay plan hash mismatch")
    sig = signature(c)
    if header.get("version") not in (2, 3, 4) or any(
        header.get(k) != sig[k] for k in ("model", "dp", "tp", "pp", "output_range")
    ):
        raise ValueError("replay needs matching topology, model and output range")
    target = c["test"].get("kvaf_budget")
    if header["version"] == 2:
        limit = header.get("rank_token_budget")
        if (
            type(limit) is not int
            or limit <= 0
            or (not target and limit != sig["rank_token_budget"])
        ):
            raise ValueError("replay needs matching version-2 budget")
    elif header["version"] == 4:
        if (
            not target
            or "layout" not in target
            or header.get("budget_mode") != "kvaf_pools"
        ):
            raise ValueError("v4 plan requires KVAF pool_file")
    elif not target or header.get("budget_mode") != "kvaf_hbm":
        raise ValueError("v3 plan requires kvaf_budget")
    if not rows:
        raise ValueError("empty budget plan")
    seen = set()
    usage = [0] * header["dp"]
    counts = [0] * header["dp"]
    limits = header["output_range"]
    for row in rows:
        sid, ids, output = (
            row["sample_id"],
            row["prompt_token_ids"],
            row["output_tokens"],
        )
        rank, order = row["target_rank"], row["rank_order"]
        if (
            not isinstance(sid, str)
            or not sid
            or sid in seen
            or not valid_ids(ids)
            or type(output) is not int
            or not limits["min"] <= output <= limits["max"]
            or len(ids) + output > c["test"]["max_model_len"]
            or type(rank) is not int
            or not 0 <= rank < header["dp"]
            or type(order) is not int
            or order != counts[rank]
        ):
            raise ValueError(f"invalid replay plan row {sid!r}")
        counts[rank] += 1
        usage[rank] += len(ids) + output
        if header["version"] == 2 and usage[rank] > header["rank_token_budget"]:
            raise ValueError(f"rank {rank} exceeds its token budget")
        seen.add(sid)
    if counts != header.get("requests_by_rank") or usage != header.get(
        "reserved_tokens_by_rank"
    ):
        raise ValueError("plan reservation totals mismatch")
    if header["version"] == 3:
        source = bc.normalize(header.get("kvaf_budget"), header["dp"])
        if bc.summarize(source, rows, verify=True) != header.get("kvaf_summary"):
            raise ValueError("plan KVAF totals mismatch")
    longest = header.get("warmup_policy") == "rank-longest-prefix"
    if header["version"] == 4:
        source = header["kvaf_budget"]
        kvaf_pools.validate(source["layout"], header["dp"])
        if kvaf_pools.summarize(source, rows, longest) != header.get("pool_summary"):
            raise ValueError("plan KVAF pool totals mismatch")
    if target and "layout" in target:
        kvaf_pools.summarize(target, rows, longest or bool(c.get("_replay_dataset")))
    elif target:
        bc.summarize(target, rows)
    return dict(**header, plan_hash=expected), rows


def rank_summary(plan, measured=()):
    groups = {}
    actual = {r.get("sample_id"): r for r in measured}
    for row in plan:
        groups.setdefault(row["target_rank"], []).append(row)
    result = []
    for rank, group in sorted(groups.items()):
        lengths = [len(r["prompt_token_ids"]) for r in group]
        outputs = [r["output_tokens"] for r in group]
        responses = [actual.get(r["sample_id"], {}) for r in group]
        uncached = [r.get("uncached_tokens") for r in responses]
        produced = [r.get("usage", {}).get("completion_tokens") for r in responses]
        first = [
            r["start"] + r["client_ttft_ms"] / 1000
            for r in responses
            if r.get("client_ttft_ms") is not None
        ]
        starts = [r["start"] for r in responses if "start" in r]
        result.append(
            dict(
                rank=rank,
                requests=len(group),
                input_sum=sum(lengths),
                input_min=min(lengths),
                input_median=median(lengths),
                input_max=max(lengths),
                output_min=min(outputs),
                output_median=median(outputs),
                output_max=max(outputs),
                actual_output_sum=sum(produced) if None not in produced else None,
                uncached_sum=sum(uncached) if None not in uncached else None,
                uncached_max=max(uncached) if None not in uncached else None,
                send_span_ms=(max(starts) - min(starts)) * 1000
                if len(starts) == len(group)
                else None,
                first_token_span_ms=(max(first) - min(first)) * 1000
                if len(first) == len(group)
                else None,
            )
        )
    return result


def dataset_rows(path):
    with Path(path).open("rb") as source:
        number = 0
        for line in source:
            if line.strip():
                number += 1
                yield number, line


def substitute_dataset(c, header, rows, path):
    """Match by original nonblank row number, including pre-row-number plans."""
    by_number = {}
    legacy = {}
    for i, row in enumerate(rows):
        if "dataset_row" in row:
            number = row["dataset_row"]
            if type(number) is not int or number < 1 or number in by_number:
                raise ValueError(f"invalid or duplicate dataset_row {number}")
            by_number[number] = i
        else:
            legacy[row["sample_id"]] = i
    tok = None
    if legacy:
        original = Path(c["data"]["path"])
        if not original.is_file():
            raise ValueError("legacy plan needs the original A JSONL at data.path")
        matched = set()
        for number, line in dataset_rows(original):
            record = json.loads(line)
            sid = record.get("sample_id", f"row-{number}")
            if sid in legacy:
                ids, tok = dataset_tokens(c, record, sid, tok)
                i = legacy[sid]
                if (
                    sid in matched
                    or number in by_number
                    or ids != rows[i]["prompt_token_ids"]
                ):
                    raise ValueError(f"original dataset does not match plan for {sid}")
                by_number[number] = i
                matched.add(sid)
        if len(matched) != len(legacy):
            raise ValueError("original dataset missing plan samples")
    # Replace each prompt in place so a large replay does not hold both datasets.
    pending = dict(by_number)
    for number, line in dataset_rows(path):
        i = pending.pop(number, None)
        if i is None:
            continue
        row = rows[i]
        ids, tok = dataset_tokens(c, json.loads(line), row["sample_id"], tok)
        if len(ids) != len(row["prompt_token_ids"]):
            raise ValueError(f"replacement row {number}: input length mismatch")
        row.update(dataset_row=number, prompt_token_ids=ids)
        if not pending:
            break
    if pending:
        raise ValueError(f"replacement dataset missing row {min(pending)}")
    derived = dict(header)
    derived.update(
        source_plan_hash=derived.pop("plan_hash"),
        replay_dataset=Path(path).name,
        warmup_policy="rank-longest-prefix",
    )
    if derived["version"] == 4:
        derived["pool_summary"] = kvaf_pools.summarize(
            derived["kvaf_budget"], rows, longest=True
        )
    derived["plan_hash"] = plan_hash(derived, rows)
    return derived, rows


def longest_prefix_indices(rows):
    longest = {}
    for i, row in enumerate(rows):
        rank = row["target_rank"]
        if rank not in longest or len(row["prompt_token_ids"]) > len(
            rows[longest[rank]]["prompt_token_ids"]
        ):
            longest[rank] = i
    for row in rows:
        prompt = row["prompt_token_ids"]
        rank = row["target_rank"]
        if rows[longest[rank]]["prompt_token_ids"][: len(prompt)] != prompt:
            raise ValueError(
                f"rank {rank}: {row['sample_id']} is not a token prefix of the longest request"
            )
    return list(longest.values())
