import asyncio
import socket

import httpx
import pytest
import uvicorn
from starlette.responses import StreamingResponse

from dsa_bench.budget_route import BudgetRouteMiddleware, acknowledge, eligible_for
from dsa_bench.client import request
from dsa_bench.metrics import client_window, stats
from dsa_bench.plan import rank_summary


def row(*times):
    return {
        "output_events": [[t, 1] for t in times],
        "usage": {"completion_tokens": len(times)},
    }


def test_global_sse():
    a, b = row(0, 2, 3, 4, 6, 7, 8), row(2, 3, 5, 6, 8, 10)
    w = client_window([a, b], 0.125)
    assert (w["window_start"], w["window_end"]) == (2.75, 7.25)
    assert w["output_tokens"] == 5
    assert w["tpot_ms"]["p90"] == 2000
    assert stats([1, 11])["p90"] == 10
    assert sum(
        client_window([r], window=w)["output_tps"] for r in (a, b)
    ) == pytest.approx(w["output_tps"])
    for rest in [row(9, 10), row(2, 8), {"status": "FAILED"}]:
        assert client_window([a, rest])["status"] == "UNAVAILABLE"
    assert client_window([a, b], expected=3)["status"] == "UNAVAILABLE"
    assert client_window([a, b], preemptions=1)["status"] == "INVALID"


def test_rank_lengths():
    r = rank_summary(
        [
            dict(
                sample_id=str(i),
                target_rank=1,
                prompt_token_ids=[1] * i,
                output_tokens=10,
            )
            for i in (7, 2, 5, 4)
        ]
    )[0]
    assert (r["input_min"], r["input_median"], r["input_max"]) == (2, 4.5, 7)


def test_http_ack_before_first_output():
    asyncio.run(check_http_ack())


async def check_http_ack():
    release = asyncio.Event()
    rid = "dsabudget-" + "a" * 32 + "-0-warm"

    async def app(scope, receive, send):
        while (await receive()).get("more_body"):
            pass

        async def stream():
            selection = eligible_for("cmpl-" + rid + "-0", 2)
            assert selection[1] == {1}
            acknowledge(selection, 1)
            await release.wait()
            yield 'data: {"choices":[{"token_ids":[4]}],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\ndata: [DONE]\n\n'

        await StreamingResponse(stream(), media_type="text/event-stream")(
            scope, receive, send
        )

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        server = uvicorn.Server(
            uvicorn.Config(
                BudgetRouteMiddleware(app),
                lifespan="off",
                log_level="error",
                http="h11",
                ws="none",
            )
        )
        running = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5), httpx.AsyncClient(trust_env=False) as http:
                while not server.started:
                    await asyncio.sleep(0.01)
                ack = asyncio.get_running_loop().create_future()
                task = asyncio.create_task(
                    request(
                        http,
                        url,
                        "glm",
                        [3],
                        1,
                        rid,
                        headers={"X-DSA-Allowed-Ranks": '{"dp":2,"eligible":[1]}'},
                        route_ack=ack,
                    )
                )
                try:
                    assert await ack == 1
                    assert not task.done()
                finally:
                    release.set()
                assert (await task)["status"] == "PASSED"
                bad = await http.post(
                    url + "/v1/completions", headers={"X-DSA-Allowed-Ranks": "{}"}
                )
                assert bad.status_code == 400
                with pytest.raises(ValueError):
                    eligible_for(rid, 2)
        finally:
            release.set()
            server.should_exit = True
            await running
