#!/usr/bin/env python3
"""Build exact-length synthetic token-ID prompts with different first tokens.

For throughput/load control only, not a language-quality benchmark. Existing
text datasets can instead be passed to the runner with --tokenizer.
"""
import argparse
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', required=True, help='local served model/tokenizer directory')
    p.add_argument('--input', type=int, required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if min(a.input, a.count) <= 0: p.error('input and count must be positive')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    special = set(tokenizer.all_special_ids)
    vocab = sorted(set(tokenizer.get_vocab().values()) - special)
    if a.count > len(vocab): p.error('count exceeds available independent first-token IDs')
    rng = random.Random(a.seed)
    first = rng.sample(vocab, a.count)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w') as f:
        for i in range(a.count):
            ids = [first[i]] + rng.choices(vocab, k=a.input - 1)
            f.write(json.dumps({'prompt_token_ids': ids, 'source': 'synthetic-token-ids',
                                'seed': a.seed, 'index': i}) + '\n')
    print(f'{a.output}: {a.count} independent rows x {a.input} tokens')


if __name__ == '__main__': main()
