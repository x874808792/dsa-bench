#!/usr/bin/env python3
"""Print existing summary files without rerunning or modifying reports."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd_barrier.reporting import render_report
from pd_barrier.metrics import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, nargs='+')
    parser.add_argument('--recompute', action='store_true', help='Recompute from sibling events.jsonl without changing saved reports')
    args=parser.parse_args()
    for path in args.summary:
        print('报告:', path)
        report=json.loads(path.read_text())
        if args.recompute:
            events=[json.loads(line) for line in path.with_name('events.jsonl').read_text().splitlines() if line.strip()]
            perf=report.get('performance') or {}
            report['performance']=summarize(report['manifest'],events,perf.get('window_trim_each_end',.1))
        print(render_report(report))

if __name__=='__main__': main()
