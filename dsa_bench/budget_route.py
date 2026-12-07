"""ASGI middleware and optional hook for the internal vLLM DP router."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

_ROUTE = re.compile(r"dsabudget-[0-9a-f]{32}-[0-9]+-warm")
# Both ASGI and the internal DP client run in the same API process.
_pending = {}


class BudgetRouteMiddleware:
    """Delay only the warmup response headers until the router chooses a rank."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].endswith("/v1/completions"):
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if b"x-dsa-allowed-ranks" not in headers:
            return await self.app(scope, receive, send)
        rid = headers.get(b"x-request-id", b"").decode("ascii", errors="replace")
        try:
            data = json.loads(headers[b"x-dsa-allowed-ranks"])
            if (
                not _ROUTE.fullmatch(rid)
                or rid in _pending
                or b"x-data-parallel-rank" in headers
                or not isinstance(data, dict)
                or type(data.get("dp")) is not int
                or data["dp"] < 2
                or not isinstance(data.get("eligible"), list)
                or not data["eligible"]
                or any(
                    type(i) is not int or not 0 <= i < data["dp"]
                    for i in data["eligible"]
                )
            ):
                raise ValueError
        except (ValueError, UnicodeError):
            await send({"type": "http.response.start", "status": 400, "headers": []})
            return await send(
                {"type": "http.response.body", "body": b"invalid budget route"}
            )
        decision = asyncio.get_running_loop().create_future()
        _pending[rid] = (data["dp"], decision, set(data["eligible"]))
        flush = None

        async def respond(message):
            rank = await decision
            await send(
                {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"x-dsa-selected-rank", str(rank).encode()),
                    ],
                }
            )

        async def intercept(message):
            nonlocal flush
            if message["type"] == "http.response.start" and message["status"] == 200:
                # Do not block StreamingResponse from iterating its lazy generator.
                flush = asyncio.create_task(respond(message))
                return
            if flush is not None:
                if not decision.done():
                    decision.set_exception(
                        RuntimeError("missing vLLM budget router hook")
                    )
                await flush
            await send(message)

        try:
            await self.app(scope, receive, intercept)
        finally:
            del _pending[rid]
            if flush is not None:
                if not flush.done():
                    flush.cancel()
                await asyncio.gather(flush, return_exceptions=True)


def eligible_for(request_id, dp):
    marker = _ROUTE.search(request_id)
    if not marker:
        return None
    entry = _pending.get(marker[0])
    if entry is None or entry[0] != dp:
        raise ValueError("missing budget middleware or wrong internal DP size")
    return entry[1:]


def acknowledge(selection, rank):
    if selection is None:
        return
    decision, ranks = selection
    if rank not in ranks or decision.done():
        raise ValueError("duplicate or ineligible budget route")
    decision.set_result(rank)


# Match the pinned router's selection loop. Keep scoring, tie-breaking, and
# in-flight accounting in the original implementation.
EDITS = (
    (
        "            current_counts = self.lb_engines\n",
        "            from dsa_bench.budget_route import eligible_for, acknowledge\n"
        "            selection = eligible_for(request.request_id, len(self.core_engines))\n"
        "            current_counts = self.lb_engines\n",
    ),
    (
        "                waiting, running, kv_cache_usage = current_counts[idx]\n",
        "                if selection is not None and idx not in selection[1]:\n"
        "                    continue\n                waiting, running, kv_cache_usage = current_counts[idx]\n",
    ),
    (
        "            current_counts[eng_index][0] += self.client_count\n",
        "            acknowledge(selection, eng_index)\n"
        "            current_counts[eng_index][0] += self.client_count\n",
    ),
)


def patch(path, restore=False):
    import ast
    import tempfile

    source = path.read_text()
    present = [source.count(after) for _, after in EDITS]
    if all(n == 1 for n in present):
        if not restore:
            return
        edits = [(after, before) for before, after in EDITS]
    elif any(present) or "from dsa_bench.budget_route import" in source:
        raise ValueError("partially patched internal DP router")
    elif restore:
        if not all(source.count(before) == 1 for before, _ in EDITS):
            raise ValueError("unrecognized internal DP router")
        return
    else:
        edits = EDITS
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("unsupported or partially patched internal DP router")
        source = source.replace(before, after)
    ast.parse(source)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(source)
    os.chmod(f.name, path.stat().st_mode)
    os.replace(f.name, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Install the Native APC token-budget hook"
    )
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    patch(args.vllm_root / "vllm/v1/engine/core_client.py", args.restore)
