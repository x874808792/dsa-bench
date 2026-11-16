"""Unit tests: works with unrelated local modifications and never clobbers them."""
from __future__ import annotations
import difflib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[1] / 'scripts' / 'install_ascend_barrier_compatible.py'

class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'vllm-ascend'
        self.target = self.root / 'vllm_ascend' / 'platform.py'
        self.target.parent.mkdir(parents=True)
        self.official = ('from __future__ import annotations\n\nclass NPUPlatform:\n    pass\n\n'
                         + ''.join(f'BASE_STABLE_{i} = {i}\n' for i in range(6)))
        self.base = self.official + 'CUSTOM_LOCAL_FLAG = 42\n'
        self.target.write_text(self.base)
        self.modified = self.base.replace('    pass\n', '    barrier_enabled = True\n')
        official_modified = self.official.replace('    pass\n', '    barrier_enabled = True\n')
        diff = ''.join(difflib.unified_diff(
            self.official.splitlines(keepends=True),
            official_modified.splitlines(keepends=True),
            fromfile='a/vllm_ascend/platform.py',
            tofile='b/vllm_ascend/platform.py',
        ))
        self.patch = Path(self.tmp.name) / 'ascend_barrier.patch'
        self.patch.write_text(diff)

    def tearDown(self):
        self.tmp.cleanup()

    def run_installer(self, *args):
        return subprocess.run([sys.executable, str(INSTALLER), '--ascend-root',str(self.root), '--patch',str(self.patch), *args], capture_output=True, text=True)

    def test_dry_run_keeps_source(self):
        p=self.run_installer('--dry-run')
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(self.target.read_text(),self.base)
        self.assertFalse(self.target.with_name('platform.py.before_pd_barrier_phase1').exists())

    def test_install_preserves_local_change_and_is_idempotent(self):
        p=self.run_installer()
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn('CUSTOM_LOCAL_FLAG = 42',self.target.read_text())
        self.assertIn('barrier_enabled = True',self.target.read_text())
        p2=self.run_installer()
        self.assertEqual(p2.returncode,0,p2.stderr)
        self.assertIn('[ALREADY_PATCHED]',p2.stdout)

    def test_conflict_keeps_original(self):
        old=self.base.replace('    pass\n', '    return 42\n')
        self.target.write_text(old)
        p=self.run_installer()
        self.assertNotEqual(p.returncode,0)
        self.assertEqual(self.target.read_text(),old)

    def test_restore_and_refuse_post_install_mutation(self):
        self.assertEqual(self.run_installer().returncode,0)
        self.target.write_text(self.target.read_text()+'\nNEWER_MODIFICATION = True\n')
        p=self.run_installer('--restore')
        self.assertNotEqual(p.returncode,0)
        self.assertIn('NEWER_MODIFICATION',self.target.read_text())
        self.target.write_text(self.modified)
        p2=self.run_installer('--restore')
        self.assertEqual(p2.returncode,0,p2.stderr)
        self.assertEqual(self.target.read_text(),self.base)

if __name__=='__main__':
    unittest.main()
