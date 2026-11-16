"""Offline tests: real proxy ASGI path + simulated P/D HTTP backends.

No NPU is required. benchmark.py is optional for these routing-only tests;
when absent only its TestError base class is stubbed for adapter import.
"""
from __future__ import annotations
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import pd_round_robin as rr

# The existing base runner is not distributed with the Phase 1 package.
# This explicit stub is import-only; it does not simulate run_level or metrics.
if 'benchmark' not in sys.modules and importlib.util.find_spec('benchmark') is None:
    stub = ModuleType('benchmark')
    stub.TestError = type('TestError', (Exception,), {})
    sys.modules['benchmark'] = stub
import benchmark_native_apc_pd as pd

import httpx
from fastapi import HTTPException
PROXY = ROOT / 'examples/disaggregated_prefill_v1/load_balance_proxy_server_example_pd.py'
spec = importlib.util.spec_from_file_location('rr_proxy_under_test', PROXY)
proxy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proxy
spec.loader.exec_module(proxy)


class PlanTests(unittest.TestCase):
    def test_balanced_plans(self):
        for d in (1, 2, 8, 16):
            for batch in (1, 2, 3, 4):
                plan = rr.build_round_robin_plan(d, batch)
                self.assertEqual([r['decode_rank'] for r in plan], list(range(d)) * batch)
                self.assertEqual(Counter(r['decode_rank'] for r in plan), {r: batch for r in range(d)})
                self.assertEqual({(r['decode_rank'], r['request_index_per_rank']) for r in plan},
                                 {(rank, index) for rank in range(d) for index in range(batch)})

    def test_invalid_plan_inputs(self):
        for d, batch in ((0, 1), (2, 0), (-1, 3), (2, True), (2.5, 1)):
            with self.assertRaises(ValueError):
                rr.build_round_robin_plan(d, batch)

    def test_headers_and_replay_are_order_independent(self):
        plan = rr.build_round_robin_plan(8, 4)
        original = {'Authorization': 'Bearer test', 'x-data-parallel-rank': '99'}
        warm = {r['request_index']: rr.route_headers(original, r['decode_rank'], 8) for r in plan}
        random.Random(11).shuffle(plan)
        with ThreadPoolExecutor(16) as pool:
            replay = list(pool.map(lambda row: (row['request_index'], rr.route_headers(original, row['decode_rank'], 8)), plan))
        self.assertEqual(warm, dict(replay))
        self.assertEqual(original['x-data-parallel-rank'], '99')
        self.assertTrue(all('x-data-parallel-rank' not in h for h in warm.values()))

    def test_adapter_constructs_real_routing_headers(self):
        def headers(config, *, dp_rank=None, request_id=None):
            return {'X-data-parallel-rank': str(dp_rank), 'X-Request-Id': request_id}
        config = SimpleNamespace(data_parallel_size=2)
        wrapped = pd.make_pd_headers(headers, mode='round-robin')
        for rank in (0, 1):
            result = wrapped(config, dp_rank=rank, request_id=f'WARM-L2-DP{rank}-R1')
            self.assertEqual(result['X-PD-Decode-Rank'], str(rank))
            self.assertEqual(result['X-PD-Prefill-Rank'], '0')
            self.assertNotIn('X-data-parallel-rank', result)
        with self.assertRaises(ValueError):
            wrapped(config, dp_rank=2)
        self.assertNotIn('X-PD-Decode-Rank', wrapped(config))
        self.assertNotIn('X-data-parallel-rank', pd.make_pd_headers(headers, mode='load-balance')(config, dp_rank=1))
        self.assertEqual(pd.make_pd_headers(headers, mode='dp-rank')(config, dp_rank=1)['X-data-parallel-rank'], '1')

    def test_asymmetric_topology_accepted_and_mismatches_rejected(self):
        cfg = dict(prefill_dp_size=1, decode_dp_size=2)
        pd.validate_pd_mode_config(SimpleNamespace(data_parallel_size=2), cfg, mode='round-robin')
        for changed in (dict(cfg, prefill_dp_size=2), dict(cfg, decode_dp_size=8)):
            with self.assertRaises(pd.PDNativeAPCError):
                pd.validate_pd_mode_config(SimpleNamespace(data_parallel_size=2), changed, mode='round-robin')

    def test_rank_count_validation_rejects_missing_or_misrouted_results(self):
        rr.validate_rank_counts([SimpleNamespace(dp_rank=r) for r in [0, 1, 0, 1]], 2, 2)
        for ranks in ([0, 1, 1], [0, 0, 0, 1], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                rr.validate_rank_counts([SimpleNamespace(dp_rank=r) for r in ranks], 2, 2)

    def test_cli_preserves_round_robin_in_sweep_arguments(self):
        with mock.patch.object(pd.bench, 'load_dotenv', return_value={}, create=True):
            mode, args = pd.parse_pd_args(['--pd-disag', '--pd-mode', 'round-robin',
                '--input', '8192,65536', '--output', '1024', '--batch-sizes', '1,2'])
        self.assertEqual(mode, 'round-robin')
        self.assertEqual(args.input_tokens, '8192,65536')
        self.assertEqual(args.batch_sizes, '1,2')

    def test_affinity_payload_is_stable(self):
        wrapped = pd.make_pd_completion_payload(lambda c, s, **kw: json.dumps({'prompt': [1, 2], 'max_tokens': kw['max_tokens']}).encode(), mode='round-robin')
        warm = json.loads(wrapped(None, None, variant=19, max_tokens=1))
        measured = json.loads(wrapped(None, None, variant=19, max_tokens=32))
        self.assertEqual(warm['prompt'], measured['prompt'])
        self.assertEqual(warm['user'], measured['user'])


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.s = proxy.SharedProxyScheduler([('p', 8090)], [('d', 8090), ('d', 8091)])

    def test_contract_and_wrong_topology(self):
        contract = self.s.routing_contract()
        rr.validate_proxy_contract(contract, 2, prefill_url='http://p:8090', decode_urls=('http://d:8090', 'http://d:8091'))
        for changed in ({}, dict(contract, version=0), dict(contract, backend_rank_headers=True)):
            with self.assertRaises(ValueError):
                rr.validate_proxy_contract(changed, 2)
        with self.assertRaises(ValueError):
            rr.validate_proxy_contract(contract, 8)
        with self.assertRaises(ValueError):
            rr.validate_proxy_contract(contract, 2, decode_urls=('http://d:8090',))

    def test_busy_rank_is_selected_and_accounting_balances(self):
        p = self.s.begin_request(10, None, 0)
        d = self.s.pick_decoder(10000, 0)
        self.assertEqual(self.s.pick_decoder(2, 0)['port'], 8090)
        self.s.release_decoder(d['key'], 2)
        self.s.finish_request(p['key'], 10, d['key'], 10000, True)
        self.assertEqual(self.s.request_num, 0)
        self.assertEqual(self.s.decoders[d['key']].active_tokens, 0)

    def test_removal_does_not_renumber_or_fallback(self):
        self.s.remove_instances(proxy.ServerRole.DECODE, [('d', 8090)])
        self.s.finalize_tainted_instances()
        with self.assertRaises(RuntimeError):
            self.s.pick_decoder(1, 0)
        self.assertEqual(self.s.pick_decoder(1, 1)['port'], 8091)
        with self.assertRaises(ValueError):
            self.s.pick_decoder(1, 2)
        self.assertFalse(self.s.routing_contract()['decode'][0]['available'])

    def test_threaded_reservations_and_releases(self):
        def run(i):
            rank = i % 2
            p = self.s.begin_request(1, None, 0)
            d = self.s.pick_decoder(1, rank)
            self.s.finish_request(p['key'], 1, d['key'], 1, True)
            return d['port']
        with ThreadPoolExecutor(16) as pool:
            ports = list(pool.map(run, range(200)))
        self.assertEqual(Counter(ports), {8090: 100, 8091: 100})
        self.assertEqual(self.s.request_num, 0)
        self.assertTrue(all(d.active_tokens == 0 for d in self.s.decoders.values()))

    def test_rank_headers_fail_closed(self):
        for headers in ({'X-PD-Decode-Rank': '1'}, {'X-PD-Prefill-Rank': '0', 'X-PD-Decode-Rank': '-1'},
                        {'X-PD-Prefill-Rank': '0', 'X-PD-Decode-Rank': '1', 'X-data-parallel-rank': '0'},
                        {'X-PD-Prefill-Rank': '0', 'X-PD-Decode-Rank': '١'}):
            with self.assertRaises(HTTPException):
                proxy.parse_endpoint_rank_headers(headers)


class ProxyIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.scheduler = proxy.SharedProxyScheduler([('p', 8090)], [('d', 8090), ('d', 8091)])
        self.runtime = proxy.WorkerRuntime(self.scheduler)
        self.seen = []
        self.failure = None
        self.metadata = {'remote_request_id': 'from-p', 'remote_engine_id': 'engine-p',
                         'remote_host': 'p', 'remote_port': 30100,
                         'remote_block_ids': [[1, 2]], 'do_remote_prefill': True}
        async def backend(request):
            body = json.loads(request.content)
            self.seen.append((request.url.host, request.url.port, dict(request.headers), body))
            self.assertNotIn('x-data-parallel-rank', request.headers)
            self.assertNotIn('x-pd-decode-rank', request.headers)
            if request.url.host == 'p':
                if self.failure == 'prefill':
                    return httpx.Response(500, json={'error': 'P failed'})
                await asyncio.sleep(0.001 if '1' in request.headers.get('x-request-id', '') else 0)
                return httpx.Response(200, json={'kv_transfer_params': self.metadata,
                    'usage': {'prompt_tokens_details': {'cached_tokens': 128}}})
            self.assertEqual(body['kv_transfer_params'], self.metadata)
            if self.failure == 'decode':
                return httpx.Response(503, json={'error': 'D failed'})
            return httpx.Response(200, json={'choices': [{'text': 'OK', 'finish_reason': 'length'}],
                'usage': {'prompt_tokens': 128, 'completion_tokens': body['max_tokens']}})
        for role, hosts in ((proxy.ServerRole.PREFILL, [('p', 8090)]), (proxy.ServerRole.DECODE, [('d', 8090), ('d', 8091)])):
            for host, port in hosts:
                self.runtime._clients[role][proxy.server_key(host, port)] = httpx.AsyncClient(
                    base_url=f'http://{host}:{port}/v1', transport=httpx.MockTransport(backend))
        self.patches = [mock.patch.object(proxy, 'runtime', self.runtime), mock.patch.object(proxy, 'global_args',
            SimpleNamespace(enable_prefill_affinity=False, max_retries=1, retry_delay=0))]
        for patch in self.patches:
            patch.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url='http://proxy')

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.runtime.close()
        for patch in reversed(self.patches):
            patch.stop()

    async def send(self, row, phase):
        headers = pd.make_pd_headers(lambda c, **kw: {'X-Request-Id': kw['request_id']}, mode='round-robin')(
            SimpleNamespace(data_parallel_size=2), dp_rank=row['decode_rank'],
            request_id=f"{phase}-{row['request_index']}")
        return await self.client.post('/v1/completions', headers=headers, json={
            'model': 'glm', 'prompt': f"request {row['request_index']} independent prompt", 'stream': False,
            'max_tokens': 1 if phase == 'warm' else 32})

    async def test_warmup_and_measurement_route_through_real_proxy(self):
        contract = (await self.client.get('/pd/routing')).json()
        rr.validate_proxy_contract(contract, 2)
        plan = rr.build_round_robin_plan(2, 3)
        for phase, rows in (('warm', plan), ('measure', list(reversed(plan)))):
            responses = await asyncio.gather(*(self.send(row, phase) for row in rows))
            for row, response in zip(rows, responses):
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers['X-PD-Decode-Rank'], str(row['decode_rank']))
                self.assertEqual(response.headers['X-PD-Decode-Endpoint'], f"d:{8090 + row['decode_rank']}")
                self.assertEqual(response.headers['X-PD-Prefill-Endpoint'], 'p:8090')
                self.assertGreater(response.json()['usage']['completion_tokens'], 0)
        self.assertEqual(Counter(port for host, port, _, _ in self.seen if host == 'd'), {8090: 6, 8091: 6})
        by_id = {headers['x-request-id']: (port, body['prompt']) for host, port, headers, body in self.seen if host == 'd'}
        for row in plan:
            i = row['request_index']
            self.assertEqual(by_id[f'warm-{i}'], by_id[f'measure-{i}'])
        self.assertEqual(self.scheduler.request_num, 0)
        self.assertTrue(all(d.active_tokens == 0 for d in self.scheduler.decoders.values()))

    async def test_invalid_rank_rejected_before_prefill(self):
        response = await self.client.post('/v1/completions', headers={'X-PD-Prefill-Rank':'0','X-PD-Decode-Rank':'2'}, json={'model':'glm'})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.seen, [])

    async def test_removed_rank_returns_503_without_fallback(self):
        self.scheduler.remove_instances(proxy.ServerRole.DECODE, [('d', 8090)])
        response = await self.send(rr.build_round_robin_plan(2, 1)[0], 'measure')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.seen, [])

    async def test_upstream_failures_release_reservations(self):
        for failure, status in (('prefill', 500), ('decode', 503)):
            self.failure = failure
            response = await self.send(rr.build_round_robin_plan(2, 1)[1], 'measure')
            self.assertEqual(response.status_code, status)
            self.assertEqual(self.scheduler.request_num, 0)
            self.assertTrue(all(d.active_tokens == 0 for d in self.scheduler.decoders.values()))
            self.assertTrue(all(p.active_kv_cache == 0 for p in self.scheduler.prefillers.values()))

    async def test_cancellation_during_prefill_releases_reservation(self):
        with mock.patch.object(proxy, 'send_request_to_service', side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await proxy.assign_instances('/completions', {'model': 'glm'}, 10,
                    is_initial_request=True, prefill_rank=0, decode_rank=1)
        self.assertEqual(self.scheduler.request_num, 0)
        self.assertTrue(all(p.active_kv_cache == 0 for p in self.scheduler.prefillers.values()))

    async def test_reassignment_keeps_decode_endpoint(self):
        body = {'model': 'glm', 'prompt': 'test', 'max_tokens': 32}
        info = await proxy.assign_instances('/completions', body, 1, is_initial_request=True, prefill_rank=0, decode_rank=1)
        replacement = await proxy.reassign_instances('/completions', body, 1, info,
            previous_prefiller_kv_released=False, prefill_rank=0, decode_rank=1)
        self.assertEqual(replacement.decoder_key, info.decoder_key)
        await proxy._finish_instance(self.runtime, replacement, release_prefill_kv=True)
        self.assertEqual(self.scheduler.request_num, 0)

if __name__ == '__main__':
    unittest.main()


class ModeSpecificTPOTValidationTests(unittest.TestCase):
    @staticmethod
    def _result(case_id, started_at, offsets):
        return SimpleNamespace(
            case_id=case_id,
            started_at=started_at,
            stream_token_events=[(float(offset), 1) for offset in offsets],
        )

    @staticmethod
    def _percentile(values, quantile):
        ordered = sorted(float(value) for value in values)
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def test_load_balance_uses_per_request_windows_without_apc_common_window(self):
        # The two requests do not overlap at all: request A ends at 40ms,
        # request B starts at 110ms. LB must still calculate each request's
        # own steady-state intervals and must not demand a shared APC window.
        results = [
            self._result("LB-A", 100.0, [10, 20, 30, 40]),
            self._result("LB-B", 100.1, [10, 20, 30, 40]),
        ]
        with mock.patch.object(pd.bench, "percentile", side_effect=self._percentile, create=True):
            summary = pd.summarize_load_balance_steady_tpot(
                results, decode_warmup_tokens=1
            )

        self.assertEqual(summary["window_scope"], "per_request")
        self.assertFalse(summary["apc_common_window_required"])
        self.assertIsNone(summary["common_window_ms"])
        self.assertEqual(summary["request_count"], 2)
        self.assertEqual(summary["sampled_token_intervals"], 6)
        self.assertAlmostEqual(summary["avg_ms"], 10.0, places=6)
        self.assertAlmostEqual(summary["request_window_ms"]["min"], 30.0, places=6)
        self.assertAlmostEqual(summary["request_window_ms"]["max"], 30.0, places=6)

    def test_same_non_overlapping_requests_fail_round_robin_common_window(self):
        results = [
            self._result("RR-A", 100.0, [10, 20, 30, 40]),
            self._result("RR-B", 100.1, [10, 20, 30, 40]),
        ]
        # RR deliberately keeps the strict Native APC all-requests-active
        # common-window rule. This is the behavior LB must no longer inherit.
        with self.assertRaises(
            pd.native.NativeAPCError,
            msg="RR must reject a missing shared Decode window",
        ):
            pd.native.summarize_steady_tpot(results, decode_warmup_tokens=1)

    def test_load_balance_fails_if_a_request_has_no_own_steady_state_interval(self):
        results = [
            self._result("LB-A", 100.0, [10, 20, 30]),
            self._result("LB-B", 100.1, [10]),
        ]
        with mock.patch.object(pd.bench, "percentile", side_effect=self._percentile, create=True):
            with self.assertRaises(pd.PDNativeAPCError):
                pd.summarize_load_balance_steady_tpot(
                    results, decode_warmup_tokens=1
                )


class ModeSpecificDecodeTPSTests(unittest.TestCase):
    @staticmethod
    def _result(case_id, lane, started_at):
        # Two requests intentionally do not overlap: lane 0 emits at 100.01-
        # 100.04s, lane 1 emits at 100.11-100.14s. This makes the original
        # all-DP full-batch window negative while each request remains valid.
        return SimpleNamespace(
            case_id=case_id,
            dp_rank=lane,
            status="ok",
            started_at=started_at,
            stream_token_events=[(10.0, 1), (20.0, 1), (30.0, 1), (40.0, 1)],
            ttft_ms=10.0,
            total_ms=45.0,
            completion_tokens=4,
        )

    @staticmethod
    def _percentile(values, quantile):
        ordered = sorted(float(value) for value in values)
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * quantile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def test_load_balance_decode_tps_does_not_require_all_dp_window(self):
        results = [
            self._result("LB-LANE0-R1", 0, 100.0),
            self._result("LB-LANE1-R1", 1, 100.1),
        ]
        tpot = {
            "avg_ms": 10.0,
            "p50_ms": 10.0,
            "p95_ms": 10.0,
            "p99_ms": 10.0,
            "sampled_token_intervals": 6,
        }
        with mock.patch.object(pd.bench, "percentile", side_effect=self._percentile, create=True):
            # Prove the original full-batch calculation rejects these same
            # results; LB must use its own non-overlap-aware TPS summarizer.
            with self.assertRaisesRegex(
                pd.native.NativeAPCError,
                "no positive all-DP full-batch client-SSE window",
            ):
                pd.native.summarize_original_client_sse_decode_tps(
                    results, batch_size_per_dp_rank=1, data_parallel_size=2
                )

            summary = pd.summarize_load_balance_ttft_and_decode_tps(
                results,
                batch_size_per_logical_lane=1,
                logical_lane_count=2,
                tpot_summary=tpot,
            )

        decode = summary["decode_tps"]
        self.assertAlmostEqual(decode["tps"]["global"], 8.0 / 0.130, places=6)
        self.assertAlmostEqual(decode["tps"]["per_logical_lane"], 4.0 / 0.030, places=6)
        self.assertIsNone(decode["full_batch_window_ms"])
        self.assertEqual(set(decode["per_logical_lane"]), {"0", "1"})
        self.assertAlmostEqual(
            decode["tps"]["per_logical_lane"],
            decode["tps"]["per_logical_lane_stats"]["p50"],
            places=6,
        )
        self.assertIn("does not require all requests to overlap", summary["metric_semantics"])

    def test_round_robin_keeps_strict_full_batch_decode_tps(self):
        results = [
            self._result("RR-DP0-R1", 0, 100.0),
            self._result("RR-DP1-R1", 1, 100.1),
        ]
        with self.assertRaisesRegex(
            pd.native.NativeAPCError,
            "no positive all-DP full-batch client-SSE window",
        ):
            pd.native.summarize_original_client_sse_decode_tps(
                results, batch_size_per_dp_rank=1, data_parallel_size=2
            )
