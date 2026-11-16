#!/usr/bin/env python3
"""Validate evidence produced by a real Phase 1 run, exit nonzero on failure."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd_barrier.runner import validate_trace
from pd_barrier.metrics import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('summary', type=Path)
    a = p.parse_args()
    report = json.loads(a.summary.read_text())
    if report.get('status') != 'PASSED': raise ValueError('report is not PASSED')
    events = [json.loads(line) for line in a.summary.with_name('events.jsonl').read_text().splitlines() if line]
    result = validate_trace(report['coordinator'], events)
    expected = report['manifest']['requests']
    rows = report['requests']
    if len(rows) != len(expected) or {r['request_id'] for r in rows} != set(expected):
        raise ValueError('client request set mismatch')
    for row in rows:
        if row['prefill_rank'] != expected[row['request_id']] or row['decode_rank'] != expected[row['request_id']]:
            raise ValueError('client route mismatch')
        if (row['usage']['prompt_tokens'] != report['manifest']['input_tokens'] or
                row['usage']['completion_tokens'] != report['manifest']['output_tokens']):
            raise ValueError('client token usage mismatch')
    if report.get('phase') == 2:
        stored = report.get('performance')
        if stored is None:
            raise ValueError('missing performance report')
        calculated = summarize(report['manifest'], events, stored['window_trim_each_end'])
        comparable=json.loads(json.dumps(calculated))
        # Additive metric: older reports remain verifiable from their events.
        if 'overall_tpot_observation_normalized_ms' not in stored:
            comparable.pop('overall_tpot_observation_normalized_ms',None)
        if comparable != stored:
            raise ValueError('performance report differs from raw telemetry')
        print('Batch status:', calculated['batch_status'])
        if calculated['batch_status'] in {'UNAVAILABLE', 'PARTIAL_TELEMETRY'}:
            raise ValueError('barrier passed but performance telemetry is incomplete')
    print(json.dumps(result, indent=2))
    print('PASS: Scheduler admission verified; BS mismatch is a warning; NPU simultaneous execution is not measured.')


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        raise SystemExit(1)
