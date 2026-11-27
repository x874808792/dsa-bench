"""Explicit barrier routing or least-inflight routing with connector-specific handshakes.

One process owns the routing counters and KVAF rendezvous table. No replay after
streaming starts. Closing an upstream stream propagates HTTP cancellation.
"""

import asyncio
import copy
import json
import re
import uuid
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


class Pool:
    def __init__(self, n):
        self.active = [0] * n
        self.cursor = 0

    def acquire(self, rank=None):
        if rank is None:
            rank = min(
                range(len(self.active)),
                key=lambda i: (self.active[i], (i - self.cursor) % len(self.active)),
            )
        if not 0 <= rank < len(self.active):
            raise ValueError("rank out of range")
        self.active[rank] += 1
        self.cursor = (rank + 1) % len(self.active)
        return rank

    def release(self, rank):
        if self.active[rank] <= 0:
            raise RuntimeError("routing reservation released twice")
        self.active[rank] -= 1


def create_app(
    routes,
    public_url,
    timeout=600,
    transport=None,
    *,
    connector="kvaf",
    mode="barrier",
    trace_route=None,
):
    if connector not in ("kvaf", "mooncake") or mode not in ("barrier", "lb"):
        raise ValueError("invalid proxy mode")
    if not all(
        routes.get(r) and len(set(routes[r])) == len(routes[r])
        for r in ("prefill", "decode")
    ):
        raise ValueError("nonempty distinct backend endpoints required")
    if mode == "barrier" and len(routes["prefill"]) != len(routes["decode"]):
        raise ValueError("paired routing requires equal P/D endpoint counts")
    pending = {}
    p_pool = Pool(len(routes["prefill"]))
    d_pool = Pool(len(routes["decode"]))

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            timeout=timeout,
            trust_env=False,
            transport=transport,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=256),
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.pending = pending
    app.state.p_pool = p_pool
    app.state.d_pool = d_pool

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/pd/routing")
    async def routing():
        result = {
            "policy": "explicit-endpoint-rank"
            if mode == "barrier"
            else "least-inflight",
            "connector": connector,
            "backend_rank_headers": False,
            "mode": mode,
        }
        for role, pool in [("prefill", p_pool), ("decode", d_pool)]:

            async def probe(rank, url):
                try:
                    available = (
                        await app.state.client.get(url + "/health", timeout=3)
                    ).is_success
                except httpx.HTTPError:
                    available = False
                return dict(
                    rank=rank, url=url, available=available, inflight=pool.active[rank]
                )

            result[role] = await asyncio.gather(
                *(probe(i, u) for i, u in enumerate(routes[role]))
            )
        return result

    @app.get("/v1/models")
    async def models():
        r = await app.state.client.get(routes["decode"][0] + "/v1/models")
        r.raise_for_status()
        return r.json()

    def release_prefill(entry):
        if entry["p_reserved"]:
            p_pool.release(entry["p"])
            entry["p_reserved"] = False

    @app.post("/v1/metaserver")
    async def metadata(request: Request):
        data = await request.json()
        entry = pending.get(data.get("request_id"))
        if entry is None:
            raise HTTPException(404, "unknown rendezvous request")
        if not data.get("kvaf_generation"):
            raise HTTPException(400, "missing generation")
        if entry["metadata"] is not None and entry["metadata"] != data:
            raise HTTPException(409, "rendezvous changed")
        entry["metadata"] = data
        if entry["task"] is None:
            payload = copy.deepcopy(entry["payload"])
            payload.update(stream=False, max_tokens=1, min_tokens=1)
            payload.pop("stream_options", None)
            payload["kv_transfer_params"] = dict(data)
            if entry["barrier"]:
                payload["kv_transfer_params"]["benchmark_barrier"] = entry["barrier"]

            async def prefill():
                try:
                    response = await app.state.client.post(
                        routes["prefill"][entry["p"]] + "/v1/completions",
                        json=payload,
                        headers=entry["headers"],
                    )
                    response.raise_for_status()
                    if response.json().get("error"):
                        raise ValueError("prefill returned error")
                except Exception as exc:
                    if not entry["failure"].done():
                        entry["failure"].set_result(exc)
                    raise
                finally:
                    if mode == "lb":
                        release_prefill(entry)

            entry["task"] = asyncio.create_task(prefill())
        try:
            await asyncio.shield(entry["task"])
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(request: Request):
        payload = await request.json()
        barrier = (payload.get("kv_transfer_params") or {}).get("benchmark_barrier")
        rid = (
            request.headers.get("X-Request-Id")
            or payload.get("request_id")
            or uuid.uuid4().hex
        )
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", rid):
            raise HTTPException(400, "invalid request ID")
        fixed = None
        try:
            if (
                not isinstance(payload.get("prompt"), list)
                or not payload["prompt"]
                or any(type(v) is not int or v < 0 for v in payload["prompt"])
            ):
                raise ValueError("token-ID prompt required")
            if payload.get("n", 1) != 1 or payload.get("stream") is not True:
                raise ValueError("n=1 streaming required")
            if mode == "barrier":
                fixed = int(request.headers["X-PD-Decode-Rank"])
                if fixed != int(
                    request.headers["X-PD-Prefill-Rank"]
                ) or not 0 <= fixed < len(routes["decode"]):
                    raise ValueError("invalid P/D rank")
                if not barrier or barrier["request_id"] != rid:
                    raise ValueError("barrier/request ID mismatch")
            elif barrier or any(
                k in request.headers
                for k in (
                    "X-PD-Decode-Rank",
                    "X-PD-Prefill-Rank",
                    "X-data-parallel-rank",
                )
            ):
                raise ValueError(
                    "load balance does not accept pinned rank/barrier metadata"
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        external = "cmpl-" + rid + "-0"
        if external in pending:
            raise HTTPException(409, "duplicate request")
        d = d_pool.acquire(fixed)
        p = p_pool.acquire(fixed)
        headers = {"X-Request-Id": rid}
        if request.headers.get("Authorization"):
            headers["Authorization"] = request.headers["Authorization"]
        payload["request_id"] = rid
        entry = dict(
            payload=copy.deepcopy(payload),
            p=p,
            p_reserved=True,
            d=d,
            headers=headers,
            barrier=barrier,
            metadata=None,
            task=None,
            failure=asyncio.get_running_loop().create_future(),
        )
        pending[external] = entry

        async def transfer():
            if connector == "kvaf":
                payload["kv_transfer_params"] = dict(
                    do_remote_prefill=True,
                    do_remote_decode=False,
                    metaserver=public_url.rstrip("/") + "/v1/metaserver",
                )
                if barrier:
                    payload["kv_transfer_params"]["benchmark_barrier"] = barrier
            else:
                pre = copy.deepcopy(payload)
                pre.update(stream=False, max_tokens=1, min_tokens=1)
                pre.pop("stream_options", None)
                pre["kv_transfer_params"] = dict(
                    do_remote_decode=True,
                    do_remote_prefill=False,
                    remote_engine_id=None,
                    remote_block_ids=None,
                    remote_host=None,
                    remote_port=None,
                )
                response = await app.state.client.post(
                    routes["prefill"][p] + "/v1/completions", json=pre, headers=headers
                )
                response.raise_for_status()
                meta = response.json().get("kv_transfer_params")
                if not meta or not meta.get("do_remote_prefill"):
                    raise ValueError("P did not return remote KV metadata")
                if mode == "lb":
                    release_prefill(entry)
                if trace_route is not None:
                    trace_route(
                        "proxy_route",
                        request_id=rid,
                        remote_request_id=meta.get("remote_request_id"),
                        remote_engine_id=meta.get("remote_engine_id"),
                    )
                payload["kv_transfer_params"] = dict(meta)
                if barrier:
                    payload["kv_transfer_params"]["benchmark_barrier"] = barrier
            async with app.state.client.stream(
                "POST",
                routes["decode"][d] + "/v1/completions",
                json=payload,
                headers=headers,
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    yield chunk
            if connector == "kvaf":
                if entry["task"] is None:
                    raise ValueError("D never performed rendezvous")
                await entry["task"]

        async def output():
            iterator = transfer()
            read = None
            try:
                async with asyncio.timeout(timeout):
                    while True:
                        read = asyncio.create_task(anext(iterator))
                        done, _ = await asyncio.wait(
                            {read, entry["failure"]},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if entry["failure"] in done:
                            raise entry["failure"].result()
                        try:
                            chunk = read.result()
                        except StopAsyncIteration:
                            break
                        yield chunk
            except Exception as exc:
                yield (
                    "data: "
                    + json.dumps({"error": type(exc).__name__ + ": " + str(exc)})
                    + "\n\n"
                ).encode()
            finally:
                if read and not read.done():
                    read.cancel()
                if read:
                    await asyncio.gather(read, return_exceptions=True)
                await iterator.aclose()
                if entry["task"]:
                    if not entry["task"].done():
                        entry["task"].cancel()
                    await asyncio.gather(entry["task"], return_exceptions=True)
                entry["failure"].cancel()
                pending.pop(external, None)
                release_prefill(entry)
                d_pool.release(d)

        return StreamingResponse(
            output(),
            media_type="text/event-stream",
            headers={"X-PD-Prefill-Rank": str(p), "X-PD-Decode-Rank": str(d)},
        )

    return app
