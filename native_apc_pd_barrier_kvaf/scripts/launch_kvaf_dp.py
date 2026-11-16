#!/usr/bin/env python3
"""Launch one API/EngineCore per logical DP rank; node script consumes BENCH_* env."""
import argparse
import os
import signal
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--devices',required=True);p.add_argument('--dp-size',type=int,required=True)
    p.add_argument('--rank-start',type=int,default=0);p.add_argument('--api-start-port',type=int,required=True)
    p.add_argument('--node-script',required=True);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();devices=a.devices.split(',')
    if any(not v.isdecimal() for v in devices) or len(set(devices))!=len(devices):p.error('unique NPU IDs required')
    if a.rank_start<0 or a.rank_start+len(devices)>a.dp_size:p.error('rank range exceeds DP size')
    if not 0<a.api_start_port<=65536-len(devices):p.error('invalid port range')
    children=[]
    try:
        for i,device in enumerate(devices):
            env=dict(os.environ,BENCH_NPU_DEVICE=device,BENCH_DP_RANK=str(a.rank_start+i),BENCH_DP_SIZE=str(a.dp_size),BENCH_API_PORT=str(a.api_start_port+i))
            print(f'rank={a.rank_start+i} physical_npu={device} api={a.api_start_port+i}',flush=True)
            if not a.dry_run:children.append(subprocess.Popen(['bash',a.node_script],env=env,start_new_session=True))
        while children:
            for child in children:
                if child.poll() is not None:return child.returncode or 1
            time.sleep(.5)
        return 0
    except KeyboardInterrupt:return 130
    finally:
        for child in children:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for child in children:
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
if __name__=='__main__':raise SystemExit(main())
