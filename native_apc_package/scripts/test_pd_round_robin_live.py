#!/usr/bin/env python3
"""Live P0/D0..Dn route smoke test. Sends real inference; no NPU timing claim.

Standard library only. Warm-up and measurement use identical text and rank.
This is a routing check, not an exact-token performance benchmark/APC proof.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import urllib.request
import uuid
from collections import Counter
from pd_round_robin import build_round_robin_plan, route_headers, validate_proxy_contract


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proxy', default='http://141.62.38.24:1999')
    parser.add_argument('--model', default='glm')
    parser.add_argument('--decode-dp-size', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--output', type=int, default=32)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--api-key', default='EMPTY')
    args = parser.parse_args(argv)
    if args.output < 1 or args.timeout <= 0:
        parser.error('--output and --timeout must be positive')
    plan = build_round_robin_plan(args.decode_dp_size, args.batch_size)
    base = args.proxy.rstrip('/')
    auth = {'Authorization': 'Bearer ' + args.api_key}
    try:
        with urllib.request.urlopen(urllib.request.Request(base + '/pd/routing', headers=auth), timeout=args.timeout) as response:
            contract = json.load(response)
        validate_proxy_contract(contract, args.decode_dp_size)
        run_id = uuid.uuid4().hex[:12]
        # Unique leading identity separates request text; exact APC block/token
        # independence is checked by the full Native runner, not this smoke test.
        prompts = {r['request_index']: f"{run_id}-{r['request_index']:08d}. "
                   + ('Explain the purpose of a computer benchmark in simple words. ' * 32)
                   for r in plan}
        waves = []
        for phase, tokens in (('warm', 1), ('measure', args.output)):
            gate = threading.Barrier(len(plan))
            def send(row):
                i, rank = row['request_index'], row['decode_rank']
                request_id = f'rr-{run_id}-{phase}-I{i}-D{rank}'
                headers = route_headers(dict(auth, **{'Content-Type': 'application/json', 'X-Request-Id': request_id}), rank, args.decode_dp_size)
                body = json.dumps({'model': args.model, 'prompt': prompts[i],
                                   'max_tokens': tokens, 'temperature': 0, 'stream': False}).encode()
                request = urllib.request.Request(base + '/v1/completions', data=body, headers=headers)
                gate.wait(timeout=args.timeout)
                with urllib.request.urlopen(request, timeout=args.timeout) as response:
                    actual = response.headers.get('X-PD-Decode-Endpoint')
                    expected = contract['decode'][rank]['endpoint']
                    if (response.headers.get('X-PD-Decode-Rank') != str(rank)
                            or actual != expected
                            or response.headers.get('X-PD-Prefill-Rank') != '0'
                            or response.headers.get('X-PD-Prefill-Endpoint') != contract['prefill'][0]['endpoint']):
                        raise RuntimeError(f'{request_id}: response route mismatch, D={actual}, expected={expected}')
                    result = json.load(response)
                completion_tokens = result.get('usage', {}).get('completion_tokens', 0)
                if not result.get('choices') or completion_tokens <= 0:
                    raise RuntimeError(f'{request_id}: empty/error completion: {result}')
                return {'request_id': request_id, 'index': i, 'decode_rank': rank,
                        'decode_endpoint': actual, 'completion_tokens': completion_tokens}
            with ThreadPoolExecutor(max_workers=len(plan)) as pool:
                results = list(pool.map(send, plan))
            counts = Counter(r['decode_rank'] for r in results)
            if counts != {r: args.batch_size for r in range(args.decode_dp_size)}:
                raise RuntimeError(f'{phase}: unbalanced routing: {counts}')
            waves.append({'phase': phase, 'requests': results})
            print(f'{phase}: PASS counts={dict(counts)}', file=sys.stderr)
        print(json.dumps({'status': 'PASS', 'scope': 'HTTP routing and nonempty inference, not KV transfer/timing proof',
                          'contract': contract, 'waves': waves}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'FAIL: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
