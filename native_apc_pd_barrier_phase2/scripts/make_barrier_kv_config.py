#!/usr/bin/env python3
"""Merge barrier settings into an existing D KV config without losing fields."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True, help='existing D --kv-transfer-config JSON file')
    p.add_argument('--url', required=True)
    p.add_argument('--token-file', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--rank', type=int, help='fixed endpoint rank, for independent EngineCore processes')
    group.add_argument('--rank-base', type=int, help='base + global data_parallel_rank, for native DP launcher')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.base.read_text())
    if cfg.get('kv_connector') != 'MooncakeConnectorV1' or cfg.get('kv_role') != 'kv_consumer':
        p.error('Phase 1 requires MooncakeConnectorV1 / kv_consumer')
    token = a.token_file.read_text().strip()
    if len(token) < 24: p.error('token must be at least 24 characters')
    rank_key, rank = ('rank', a.rank) if a.rank is not None else ('rank_base', a.rank_base)
    if rank < 0: p.error('rank must be nonnegative')
    extra = cfg.setdefault('kv_connector_extra_config', {})
    extra['benchmark_barrier'] = {'url': a.url, 'token': token, rank_key: rank,
                                  'poll_seconds': 0.01, 'lease_seconds': 5}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(cfg, indent=2) + '\n')
    a.output.chmod(0o600)
    print(a.output)


if __name__ == '__main__': main()
