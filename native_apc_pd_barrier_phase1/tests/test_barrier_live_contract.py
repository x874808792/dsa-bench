"""Real coordinator HTTP + background clients + real Proxy ASGI + fake NPU.

Model execution and DMA are explicit CPU fakes, never hardware evidence.
"""
import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import httpx
from barrier_fakes import CAPACITY, FakeScheduler, Status, request
from pd_barrier.client import RankBridge, rpc
from pd_barrier.protocol import Coordinator
from pd_barrier.runner import run_case
from pd_barrier.server import Server
from test_round_robin import proxy


class LiveContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.token = 'test-token-for-offline-contract-only'
        self.coordinator = Coordinator(2)
        self.server = Server(('127.0.0.1', 0), self.coordinator, self.token)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.bridges = [RankBridge({'rank': r, 'url': self.url, 'token': self.token}, CAPACITY) for r in range(2)]
        self.schedulers = [FakeScheduler(b) for b in self.bridges]
        for _ in range(100):
            with self.server.lock:
                if len(self.coordinator.nodes) == 2: break
            await asyncio.sleep(.01)
        self.pool = proxy.SharedProxyScheduler([('p', 8000), ('p', 8001)], [('d', 8000), ('d', 8001)])
        self.runtime = proxy.WorkerRuntime(self.pool)
        self.seen = []
        self.fail_prefill = False
        self.fail_decode = False
        self.partial = False
        self.client_cls = httpx.AsyncClient

        async def backend(req):
            body = json.loads(req.content)
            rank = req.url.port - 8000
            self.seen.append((req.url.host, rank, body))
            if req.url.host == 'p':
                self.assertNotIn('benchmark_barrier', body['kv_transfer_params'])
                self.assertEqual(body['max_tokens'], 1)
                if self.fail_prefill:
                    return httpx.Response(503, json={'error': 'P unavailable'})
                return httpx.Response(200, json={'kv_transfer_params': {'do_remote_prefill': True,
                    'remote_request_id': req.headers['x-request-id'], 'remote_engine_id': f'p{rank}',
                    'remote_block_ids': [[1, 2]], 'remote_host': 'p', 'remote_port': 30000 + rank}})
            self.assertIn('benchmark_barrier', body['kv_transfer_params'])
            if self.fail_decode:
                return httpx.Response(503, json={'error': 'D unavailable'})
            epoch, error = self.bridges[rank].read()
            logical = body['kv_transfer_params']['benchmark_barrier']['request_id']
            r = request(epoch, logical)
            sched = self.schedulers[rank]
            sched.add_request(r)
            await asyncio.sleep(.01 + rank * .01)
            sched.schedule()
            if not self.partial or rank == 0:
                sched.finished_recving_kv_req_ids.add(r.request_id)
            while r.status != Status.RUNNING:
                sched.schedule()
                if r.status == Status.FINISHED_ABORTED:
                    return httpx.Response(500, json={'error': 'aborted'})
                await asyncio.sleep(.005)
            with self.server.lock:
                self.assertEqual(self.coordinator.epoch['status'], 'RELEASED')
                self.assertEqual(len(self.coordinator.epoch['ready']), 4)
            r.output_token_ids = [1] * body['max_tokens']
            r.status = Status.FINISHED_STOPPED
            sched._free_request(r)
            chunks = [{'choices': [{'text': 'mock response', 'finish_reason': 'length'}]},
                      {'choices': [], 'usage': {'prompt_tokens': len(body['prompt']), 'completion_tokens': body['max_tokens']}}]
            raw = ''.join('data: ' + json.dumps(c) + '\n\n' for c in chunks) + 'data: [DONE]\n\n'
            return httpx.Response(200, content=raw.encode(), headers={'Content-Type': 'text/event-stream'})

        for role, host in ((proxy.ServerRole.PREFILL, 'p'), (proxy.ServerRole.DECODE, 'd')):
            for rank in range(2):
                self.runtime._clients[role][f'{host}:{8000 + rank}'] = self.client_cls(
                    base_url=f'http://{host}:{8000 + rank}/v1', transport=httpx.MockTransport(backend))
        self.patches = [mock.patch.object(proxy, 'runtime', self.runtime),
                        mock.patch.object(proxy, 'global_args', NS(enable_prefill_affinity=False, max_retries=3, retry_delay=0))]
        for p in self.patches: p.start()
        self.asgi = httpx.ASGITransport(app=proxy.app)
        self.net = httpx.AsyncHTTPTransport()
        async def multiplex(req):
            if req.url.host == 'proxy': return await self.asgi.handle_async_request(req)
            return await self.net.handle_async_request(req)
        self.transport = httpx.MockTransport(multiplex)
        token_file = Path(self.tmp.name) / 'token'; token_file.write_text(self.token)
        prompts = Path(self.tmp.name) / 'prompts.jsonl'
        prompts.write_text(''.join(json.dumps({'prompt_token_ids': [r + 100] * 128}) + '\n' for r in range(4)))
        self.args = NS(dp_size=2, prompts_jsonl=prompts, tokenizer=None, timeout=3,
                       results=Path(self.tmp.name) / 'results', token_file=token_file,
                       api_key='', proxy='http://proxy', coordinator=self.url, model='glm')

    async def asyncTearDown(self):
        for p in reversed(self.patches): p.stop()
        await self.runtime.close(); await self.net.aclose()
        for b in self.bridges: b.close()
        await asyncio.to_thread(self.server.shutdown)
        self.server.server_close(); self.thread.join(timeout=2); self.tmp.cleanup()

    async def case(self):
        def client(**kwargs): return self.client_cls(transport=self.transport, **kwargs)
        with mock.patch('pd_barrier.runner.httpx.AsyncClient', side_effect=client):
            return await run_case(self.args, 128, 16, 2)

    async def test_end_to_end_and_second_epoch_no_warmup(self):
        for _ in range(2):
            result = await self.case()
            self.assertEqual(result['status'], 'PASSED')
            self.assertEqual(len(result['requests']), 4)
            self.assertIsNone(result['decode_tps'])
        self.assertEqual(len(self.seen), 16)
        self.assertEqual(self.pool.request_num, 0)

    async def test_prefill_failure_aborts_without_retry(self):
        self.fail_prefill = True
        with self.assertRaises(httpx.HTTPStatusError): await self.case()
        self.assertLessEqual(sum(h == 'p' for h, _, _ in self.seen), 4)
        with self.server.lock: self.assertEqual(self.coordinator.epoch['status'], 'ABORTED')

    async def test_decode_failure_aborts_without_retry(self):
        self.fail_decode = True
        with self.assertRaises(httpx.HTTPStatusError): await self.case()
        self.assertLessEqual(sum(h == 'd' for h, _, _ in self.seen), 4)

    async def test_partial_transfer_times_out_without_decode(self):
        self.partial = True
        with self.assertRaises(Exception): await self.case()
        with self.server.lock:
            self.assertFalse(self.coordinator.epoch['first_scheduled'])
            self.assertEqual(self.coordinator.epoch['status'], 'ABORTED')

    async def test_auth_required(self):
        with self.assertRaises(Exception): await asyncio.to_thread(rpc, self.url, 'wrong', '/state')
