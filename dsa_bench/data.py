"""Token-ID inputs; no implicit chat template, padding, or silent truncation."""

import hashlib
import json
import random
from pathlib import Path


def tokenizer(path):
    if not path:
        raise ValueError(
            "local tokenizer required for synthetic/text data; install dsa-bench[data]"
        )
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def prepare(c, count, length, directory):
    data = c["data"]
    prompts = []
    tok = None
    if data["source"] == "synthetic":
        tok = tokenizer(c.get("tokenizer"))
        vocab = sorted(set(tok.get_vocab().values()) - set(tok.all_special_ids))
        if count > len(vocab):
            raise ValueError(
                "too many unique first tokens; reduce request count or use JSONL"
            )
        rng = random.Random(data["seed"])
        first = rng.sample(vocab, count)
        prompts = [[first[i]] + rng.choices(vocab, k=length - 1) for i in range(count)]
    else:
        with Path(data["path"]).open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids = row.get("prompt_token_ids")
                if ids is None:
                    tok = tok or tokenizer(c.get("tokenizer"))
                    text = row.get(data["text_field"], row.get("text"))
                    if not isinstance(text, str):
                        raise ValueError(
                            "JSONL requires prompt_token_ids or configured text field"
                        )
                    ids = tok.encode(text, add_special_tokens=False)
                if not isinstance(ids, list) or any(
                    type(v) is not int or v < 0 for v in ids
                ):
                    raise ValueError("invalid token IDs")
                if len(ids) < length or (
                    data["length_policy"] == "exact" and len(ids) != length
                ):
                    raise ValueError(
                        f"input row length {len(ids)} != {length}; use explicit length_policy: truncate for longer rows"
                    )
                prompts.append(ids[:length])
                if len(prompts) == count:
                    break
        if len(prompts) != count:
            raise ValueError(f"need {count} distinct rows; got {len(prompts)}")
    # Stronger than first-block independence; final token-ID payloads are sent unchanged.
    if len({p[0] for p in prompts}) != count:
        raise ValueError(
            "input first tokens are not unique: independent-prefix workload cannot be verified by this conservative check"
        )
    path = Path(directory) / "prompts.jsonl"
    with path.open("w") as f:
        for p in prompts:
            f.write(json.dumps({"prompt_token_ids": p}) + "\n")
    return (
        prompts,
        path,
        [hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts],
    )
