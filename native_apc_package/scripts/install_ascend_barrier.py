#!/usr/bin/env python3
"""Install a small opt-in scheduler selection hook in an Ascend checkout."""
import argparse
import hashlib
import os
from pathlib import Path

MARKER = '    # PD_BARRIER_PHASE1: opt-in after normal Ascend scheduler selection.\n'
HOOK = MARKER + '''    from pd_barrier.integration import configure as configure_pd_barrier
    configure_pd_barrier(vllm_config)

'''
ANCHOR = '\ndef _validate_sfa_dcp_kv_sp(vllm_config: VllmConfig) -> None:\n'
VERIFIED_SHA256 = '6d4d6b4d2ca1cfef0a30d2863f1b8bb98136e05d8b49fc2a168fc91a87223699'  # filled at packaging from the inspected upstream file


def install(path, restore=False):
    original = path.read_bytes()
    backup = path.with_name(path.name + '.before_pd_barrier_phase1')
    if restore:
        if not backup.exists():
            raise RuntimeError('backup is missing')
        expected = backup.read_bytes().decode().replace(ANCHOR, '\n' + HOOK + ANCHOR)
        if original.decode() != expected:
            raise RuntimeError('platform.py changed since install; refusing to overwrite subsequent edits')
        new = backup.read_bytes()
    else:
        if MARKER.encode() in original:
            print('already installed:', path)
            return
        if VERIFIED_SHA256 and hashlib.sha256(original).hexdigest() != VERIFIED_SHA256:
            raise RuntimeError('platform.py differs from verified RC2 source; review patches/ascend_barrier.patch against your checkout')
        text = original.decode()
        if text.count(ANCHOR) != 1:
            raise RuntimeError('unsupported platform.py layout')
        if backup.exists() and backup.read_bytes() != original:
            raise RuntimeError('existing backup differs; refusing to replace it')
        backup.write_bytes(original)
        new = text.replace(ANCHOR, '\n' + HOOK + ANCHOR).encode()
    tmp = path.with_suffix('.pd-barrier.tmp')
    tmp.write_bytes(new)
    os.chmod(tmp, path.stat().st_mode)
    os.replace(tmp, path)
    print('restored' if restore else 'installed', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ascend-root', type=Path, required=True)
    p.add_argument('--restore', action='store_true')
    a = p.parse_args()
    install(a.ascend_root / 'vllm_ascend/platform.py', a.restore)
