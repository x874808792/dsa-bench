"""Unit tests for the supplied Proxy's DP-rank forwarding patch.

Run from the repository root after placing the patched proxy at the documented
examples/disaggregated_prefill_v1 path.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROXY_PATH = (
    ROOT
    / "examples"
    / "disaggregated_prefill_v1"
    / "load_balance_proxy_server_example_pd.py"
)

spec = importlib.util.spec_from_file_location("pd_proxy_rank_test_module", PROXY_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot import patched proxy from {PROXY_PATH}")
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


class _FakeResponse:
    status_code = 200

    def raise_for_status(self):
        return None

    async def aread(self):
        return b""

    async def aiter_bytes(self):
        yield b"data: test\n\n"


class _FakeStreamContext:
    async def __aenter__(self):
        return _FakeResponse()

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeClient:
    def __init__(self):
        self.post_headers = None
        self.stream_headers = None

    async def post(self, endpoint, *, json, headers):
        self.post_headers = dict(headers)
        return _FakeResponse()

    def stream(self, method, endpoint, *, json, headers):
        self.stream_headers = dict(headers)
        return _FakeStreamContext()


class ProxyRankHeaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefill_request_forwards_rank_to_backend(self):
        os.environ["OPENAI_API_KEY"] = "EMPTY"
        client = _FakeClient()
        await proxy.send_request_to_service(
            client,
            "/completions",
            {"model": "glm", "prompt": [1, 2], "max_tokens": 16, "stream": True},
            "request-1",
            dp_rank=7,
        )
        self.assertEqual(client.post_headers["X-data-parallel-rank"], "7")
        self.assertEqual(client.post_headers["X-Request-Id"], "request-1")

    async def test_decode_stream_forwards_rank_to_backend(self):
        os.environ["OPENAI_API_KEY"] = "EMPTY"
        client = _FakeClient()
        chunks = [
            chunk
            async for chunk in proxy.stream_service_response(
                client,
                "/completions",
                {"model": "glm", "prompt": [1, 2], "max_tokens": 16, "stream": True},
                "request-2",
                dp_rank=3,
            )
        ]
        self.assertEqual(client.stream_headers["X-data-parallel-rank"], "3")
        self.assertEqual(client.stream_headers["X-Request-Id"], "request-2")
        self.assertEqual(chunks, [b"data: test\n\n"])

    async def test_no_rank_keeps_normal_proxy_behavior(self):
        os.environ["OPENAI_API_KEY"] = "EMPTY"
        client = _FakeClient()
        await proxy.send_request_to_service(
            client,
            "/completions",
            {"model": "glm", "prompt": [1, 2], "max_tokens": 16},
            "request-3",
        )
        self.assertNotIn("X-data-parallel-rank", client.post_headers)

    def test_rank_is_threaded_through_assignment_and_reassignment_apis(self):
        import inspect

        for fn in (proxy.assign_instances, proxy.reassign_instances):
            self.assertIn("dp_rank", inspect.signature(fn).parameters)


if __name__ == "__main__":
    unittest.main()
