import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from pd_barrier.integration import configure
from pd_barrier.protocol import BarrierError
from pd_barrier.verify import fingerprint, verify_runtime
from fixtures.upstream_remote_hooks import RemoteHooks

ROOT = Path(__file__).resolve().parents[1]


class InstallTests(unittest.TestCase):
    def cfg(self, cls=None, async_=True):
        return NS(kv_transfer_config=NS(kv_role='kv_consumer', kv_connector='MooncakeConnectorV1',
                    kv_connector_extra_config={'benchmark_barrier': {}}),
                  parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
                  scheduler_config=NS(scheduler_cls=cls, async_scheduling=async_))

    def test_disabled_config_does_not_change_normal_scheduler(self):
        c = self.cfg(); c.kv_transfer_config.kv_connector_extra_config = {}
        configure(c); self.assertIsNone(c.scheduler_config.scheduler_cls)

    def test_preserves_async_and_recompute_bases(self):
        cases = [(None, True, 'BarrierAsyncScheduler'), (None, False, 'BarrierScheduler'),
                 ('vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler', True, 'BarrierAsyncRecomputeScheduler'),
                 ('vllm_ascend.core.recompute_scheduler.RecomputeScheduler', False, 'BarrierRecomputeScheduler')]
        for cls, async_, expected in cases:
            c = self.cfg(cls, async_); configure(c)
            self.assertTrue(c.scheduler_config.scheduler_cls.endswith('.' + expected))
            configure(c)  # idempotent platform initialization
            self.assertTrue(c.scheduler_config.scheduler_cls.endswith('.' + expected))

    def test_rejects_layerwise_and_producer(self):
        c = self.cfg(); c.kv_transfer_config.kv_connector = 'MooncakeLayerwiseConnector'
        with self.assertRaises(BarrierError): configure(c)
        c = self.cfg(); c.kv_transfer_config.kv_role = 'kv_producer'
        with self.assertRaises(BarrierError): configure(c)

    def test_unknown_scheduler_and_tp_refused(self):
        c = self.cfg('custom.Unknown')
        with self.assertRaises(BarrierError): configure(c)
        c = self.cfg(); c.parallel_config.tensor_parallel_size = 2
        with self.assertRaises(BarrierError): configure(c)

    def test_unknown_api_is_not_silently_patched(self):
        with self.assertRaisesRegex(RuntimeError, 'differs'):
            verify_runtime(type('UnknownScheduler', (), {}))

    def test_upstream_transition_fingerprints_match_manifest(self):
        import inspect, json
        data = json.loads((ROOT/'pd_barrier/verified_api.json').read_text())
        for name in ('_try_promote_blocked_waiting_request', '_update_waiting_for_remote_kv'):
            self.assertEqual(fingerprint(inspect.getsource(getattr(RemoteHooks, name))), data['scheduler_methods'][name])

    def test_installer_backup_idempotency_and_rollback_guard(self):
        spec = importlib.util.spec_from_file_location('installer', ROOT/'scripts/install_ascend_barrier.py')
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        source = 'def _setup_worker_and_scheduler(vllm_config):\n    pass\n\n' + mod.ANCHOR + '    pass\n'
        with tempfile.TemporaryDirectory() as d, mock.patch.object(mod, 'VERIFIED_SHA256', None):
            path = Path(d)/'platform.py'; path.write_text(source)
            mod.install(path); changed = path.read_text(); ast.parse(changed)
            mod.install(path); self.assertEqual(path.read_text(), changed)
            path.write_text(changed + '# later user edit\n')
            with self.assertRaises(RuntimeError): mod.install(path, restore=True)
            path.write_text(changed); mod.install(path, restore=True)
            self.assertEqual(path.read_text(), source)
