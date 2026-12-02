"""Reproducible, self-contained variable-length Native APC request plans."""

import hashlib
import json
import random
from pathlib import Path
from statistics import median

from .data import tokenizer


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


def generate(c, batch):
    data, test = c["data"], c["test"]
    role = c["topology"]["mixed"]
    count = batch * role["dp"]
    seed = data["dataset_seed"]
    limits = test["output_range"]
    sampler = rng(seed, "samples")
    rows, seen = [], set()
    eligible = 0
    tok = None
    with open(data["path"], encoding="utf-8") as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row.get("sample_id", f"line-{line_num}")
            if not isinstance(sid, str) or not sid or sid in seen:
                raise ValueError(
                    f"line {line_num}: invalid or duplicate sample_id {sid!r}"
                )
            seen.add(sid)
            ids = row.get("prompt_token_ids")
            if ids is None:
                text = row.get(data["text_field"], row.get("text"))
                if not isinstance(text, str):
                    raise ValueError(
                        f"line {line_num}: expected text or prompt_token_ids"
                    )
                tok = tok or tokenizer(c.get("tokenizer"))
                ids = tok.encode(text, add_special_tokens=False)
            if not valid_ids(ids):
                raise ValueError(f"line {line_num}: expected nonempty token IDs")
            if len(ids) + limits["max"] > test["max_model_len"]:
                continue
            eligible += 1
            # Reservoir sampling retains at most one case of token arrays in memory.
            slot = eligible - 1 if eligible <= count else sampler.randrange(eligible)
            if slot < count:
                item = dict(
                    sample_id=sid,
                    prompt_token_ids=ids,
                    output_tokens=rng(seed, "output", sid).randint(
                        limits["min"], limits["max"]
                    ),
                )
                if slot == len(rows):
                    rows.append(item)
                else:
                    rows[slot] = item
    if eligible < count:
        raise ValueError(f"need {count} eligible samples, found {eligible}/{len(seen)}")
    rng(seed, "ranks").shuffle(rows)
    for i, row in enumerate(rows):
        row.update(target_rank=i // batch, rank_order=i % batch)
    header = dict(
        version=1,
        model=c["model"],
        dp=role["dp"],
        tp=role["tp"],
        pp=role["pp"],
        batch=batch,
        dataset_seed=seed,
        output_range=limits,
        dataset_rows=len(seen),
        eligible_rows=eligible,
    )
    return dict(**header, plan_hash=plan_hash(header, rows)), rows


def write(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as dest:
        for obj in (header, *rows):
            dest.write(canonical(obj) + "\n")


def replay(c, batch, path):
    with Path(path).open(encoding="utf-8") as source:
        header = json.loads(source.readline())
        rows = [json.loads(line) for line in source]
    expected = header.pop("plan_hash")
    if plan_hash(header, rows) != expected:
        raise ValueError("replay plan hash mismatch")
    role = c["topology"]["mixed"]
    signature = dict(
        version=1,
        model=c["model"],
        dp=role["dp"],
        tp=role["tp"],
        pp=role["pp"],
        batch=batch,
        output_range=c["test"]["output_range"],
    )
    if any(header.get(k) != v for k, v in signature.items()):
        raise ValueError("replay plan topology, model, batch or output_range mismatch")
    if len(rows) != batch * role["dp"]:
        raise ValueError("invalid replay request count")
    seen = set()
    slots = set()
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
            or not 0 <= rank < role["dp"]
            or type(order) is not int
            or not 0 <= order < batch
            or (rank, order) in slots
        ):
            raise ValueError(f"invalid replay plan row {sid!r}")
        slots.add((rank, order))
        seen.add(sid)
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
