#!/usr/bin/env python3
"""Summarize local host spans and native SDK timings; never sum overlapping spans."""
import argparse
import collections
import json
from pathlib import Path


def summarize(paths):
    stages=collections.defaultdict(list);bytes_by_path=collections.Counter();seen=set();dropped=0;profiles=collections.defaultdict(list)
    for p in paths:
        file_dropped=0
        for line in p.read_text().splitlines():
            r=json.loads(line)
            file_dropped=max(file_dropped,r.get('dropped',0))
            if 'start_ns' in r and 'end_ns' in r and r.get('status','ok')=='ok':
                stages[r['event']].append((r['end_ns']-r['start_ns'])/1e6)
            if r['event']=='PULL_BYTES':
                key=tuple(r.get(k) for k in ('rank','request_id','generation','layer','first','tokens','member','path','batch','sequence','mr_id'))
                if key not in seen:bytes_by_path[r['path']]+=r['bytes'];seen.add(key)
            for k,v in (r.get('profile') or {}).items():
                if isinstance(v,(float,int)) and k.endswith('_us'):profiles[k].append(v)
        dropped+=file_dropped
    return dict(dropped_events_reported=dropped,spans_ms={k:dict(count=len(v),mean=sum(v)/len(v),max=max(v)) for k,v in stages.items()},
        sdk_profile_us={k:dict(count=len(v),mean=sum(v)/len(v),max=max(v)) for k,v in profiles.items()},bytes=dict(bytes_by_path),
        note='Host spans overlap; do not add CPU_PULL_TOTAL/PULL_TOTAL and nested stages. SDK kernel events overlap host wait. Missing remote/P traces cannot be inferred.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(summarize(list(a.root.rglob('*.jsonl'))),ensure_ascii=False,indent=2))
