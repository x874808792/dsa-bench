#!/usr/bin/env python3
"""Patch only reviewed platform/connector files; fail closed on changed source."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def install(root,restore=False):
    source=Path(__file__).resolve().parents[1]/'patches/kvaf'
    manifest=json.loads((source/'manifest.json').read_text());changes=[]
    for rel,m in manifest.items():
        p=root/rel;b=p.read_bytes();digest=hashlib.sha256(b).hexdigest()
        if digest not in (m['before'],m['after']):raise RuntimeError('unreviewed source: '+rel)
        if m['file'] is None:continue
        backup=p.with_suffix(p.suffix+'.before_benchmark_kvaf')
        if restore:
            if digest==m['before']:continue
            data=backup.read_bytes()
            if hashlib.sha256(data).hexdigest()!=m['before']:raise RuntimeError('backup mismatch')
        else:
            if digest==m['after']:continue
            data=(source/m['file']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=m['after']:raise RuntimeError('package corrupt')
            if backup.exists() and backup.read_bytes()!=b:raise RuntimeError('backup mismatch')
        changes.append((p,backup,b,data))
    for p,backup,b,data in changes:
        if not restore:backup.write_bytes(b)
        temp=p.with_suffix(p.suffix+'.bench-tmp');temp.write_bytes(data);os.chmod(temp,p.stat().st_mode);os.replace(temp,p)
    print('restored' if restore else 'installed',len(changes),'files')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ascend-root',type=Path,required=True);p.add_argument('--restore',action='store_true')
    a=p.parse_args();install(a.ascend_root,a.restore)
