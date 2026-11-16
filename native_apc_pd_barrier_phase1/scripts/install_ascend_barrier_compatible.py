#!/usr/bin/env python3
"""Conservative platform.py patch installer for custom vllm-ascend checkouts.

Uses the EXISTING Phase 1 patch file, not a reconstructed or guessed barrier patch.
Applies the patch in a throwaway tree first, then atomically installs the result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REL = Path('vllm_ascend/platform.py')
BACKUP_SUFFIX = '.before_pd_barrier_phase1'
MANIFEST_SUFFIX = '.pd_barrier_phase1_install.json'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_apply(patch: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['git', 'apply', *args, str(patch)], cwd=cwd,
        text=True, capture_output=True, check=False,
    )


def explain(result: subprocess.CompletedProcess[str]) -> str:
    return (result.stdout + result.stderr).strip() or f'git apply exit status {result.returncode}'


def validate_patch_scope(patch: Path, temp_root: Path) -> None:
    check = git_apply(patch, temp_root, '--numstat')
    if check.returncode:
        raise RuntimeError('Cannot parse the Phase 1 patch:\n' + explain(check))
    lines = [x for x in check.stdout.splitlines() if x.strip()]
    names = [x.split('\t', 2)[-1] for x in lines]
    if names != [REL.as_posix()]:
        raise RuntimeError(
            f'Refusing patch touching paths {names!r}; expected ONLY {REL.as_posix()}. '
            'Do not apply a multi-file patch through this platform-only installer.'
        )


def atomic_bytes(path: Path, data: bytes, mode: int) -> None:
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.stage.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, data: dict) -> None:
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode()
    atomic_bytes(path, payload, 0o600)


def install(target: Path, patch: Path, dry_run: bool) -> None:
    if not target.is_file() or target.is_symlink():
        raise RuntimeError(f'Expected a regular non-symlink Python file: {target}')
    if not patch.is_file():
        raise RuntimeError(f'Phase 1 patch missing: {patch}')
    target = target.resolve()
    patch = patch.resolve()
    original = target.read_bytes()
    mode = stat.S_IMODE(target.stat().st_mode)
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    manifest = target.with_name(target.name + MANIFEST_SUFFIX)
    with tempfile.TemporaryDirectory(prefix='ascend-barrier-preflight-') as td:
        stage_root = Path(td)
        stage_file = stage_root / REL
        stage_file.parent.mkdir(parents=True)
        stage_file.write_bytes(original)
        validate_patch_scope(patch, stage_root)
        already = git_apply(patch, stage_root, '--reverse', '--check')
        if already.returncode == 0:
            print('[ALREADY_PATCHED] The requested patch is present; no files changed.')
            return
        check = git_apply(patch, stage_root, '--check')
        if check.returncode:
            raise RuntimeError(
                'Patch context does not match your customized platform.py. '
                'No files were modified. Review patches/ascend_barrier.patch; '
                'do NOT delete the original checksum guard or force overwrite.\n'
                + explain(check)
            )
        applied = git_apply(patch, stage_root)
        if applied.returncode:
            raise RuntimeError('Patch failed in the disposable test directory:\n' + explain(applied))
        updated = stage_file.read_bytes()
        if original == updated:
            raise RuntimeError('Patch produced no changes; refusing to install.')
        try:
            compile(updated.decode('utf-8'), str(target), 'exec')
        except Exception as exc:
            raise RuntimeError(f'Patched platform.py does not compile: {exc}') from exc
        print('[PREFLIGHT_OK] Patch applies cleanly; Python syntax valid.')
        print(f'  target:        {target}')
        print(f'  original SHA:  {digest(original)}')
        print(f'  patched SHA:   {digest(updated)}')
        print(f'  patch SHA:     {digest(patch.read_bytes())}')
        if dry_run:
            print('[DRY_RUN_OK] No files changed.')
            return
        if backup.exists() or manifest.exists():
            raise RuntimeError(
                f'A prior backup or install manifest exists ({backup}, {manifest}); '
                'refusing to overwrite them. Inspect the previous install first.'
            )
        if target.read_bytes() != original:
            raise RuntimeError('Target changed during preflight; aborting without modification.')
        # The fixed-name backup is created exclusively so existing backups cannot be overwritten.
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        try:
            with os.fdopen(fd, 'wb') as out:
                out.write(original)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            backup.unlink(missing_ok=True)
            raise
        try:
            atomic_bytes(target, updated, mode)
            atomic_json(manifest, {
                'target': str(target), 'backup': str(backup), 'patch': str(patch),
                'original_sha256': digest(original),
                'installed_sha256': digest(updated),
                'patch_sha256': digest(patch.read_bytes()),
            })
        except BaseException:
            # If the manifest cannot be written, retain the backup and edited file
            # for inspection rather than silently losing evidence of partial work.
            print('[WARNING] Installation encountered an error; inspect backup and target.', file=sys.stderr)
            raise
        print(f'[INSTALLED] Backup: {backup}')
        print(f'[INSTALLED] Manifest: {manifest}')


def restore(target: Path, dry_run: bool) -> None:
    target = target.resolve()
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    manifest = target.with_name(target.name + MANIFEST_SUFFIX)
    if not backup.is_file() or not manifest.is_file():
        raise RuntimeError('Both backup and manifest are required for safe restore.')
    info = json.loads(manifest.read_text())
    expected_target = str(target)
    if info.get('target') != expected_target:
        raise RuntimeError('Manifest target mismatch; refusing restore.')
    current = target.read_bytes()
    saved = backup.read_bytes()
    if digest(current) != info.get('installed_sha256'):
        raise RuntimeError('platform.py changed after patch installation; refusing to overwrite newer changes.')
    if digest(saved) != info.get('original_sha256'):
        raise RuntimeError('Backup checksum mismatch; refusing restore.')
    print('[RESTORE_PREFLIGHT_OK] Checksums verified.')
    if dry_run:
        print('[DRY_RUN_OK] No files changed.')
        return
    mode = stat.S_IMODE(target.stat().st_mode)
    atomic_bytes(target, saved, mode)
    manifest.unlink()
    # Preserve the backup after restoring, for forensic safety. Re-install requires
    # operator to archive/remove this backup after verifying the restored file.
    print(f'[RESTORED] {target} (backup intentionally retained at {backup})')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ascend-root', type=Path, required=True, help='vllm-ascend source root')
    parser.add_argument('--patch', type=Path, default=Path(__file__).resolve().parents[1] / 'patches' / 'ascend_barrier.patch')
    parser.add_argument('--dry-run', action='store_true', help='Check patch/restore without changing files')
    parser.add_argument('--restore', action='store_true', help='Restore the pre-Phase1 platform.py from a verified backup')
    args = parser.parse_args()
    target = args.ascend_root / REL
    try:
        if args.restore:
            restore(target, args.dry_run)
        else:
            install(target, args.patch, args.dry_run)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
