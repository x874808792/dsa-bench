"""SSE observations, never treating an SSE chunk as one token."""

import asyncio
import json
import time


def has_output(obj):
    for choice in obj.get("choices", []):
        delta = choice.get("delta") or {}
        if choice.get("token_ids") or any(
            choice.get(k) or delta.get(k)
            for k in ("text", "content", "reasoning", "reasoning_content")
        ):
            return True
    return False


async def events(response):
    lines = []
    async for line in response.aiter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines = []
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip())
    if lines:
        yield "\n".join(lines)


async def request(
    client,
    url,
    model,
    prompt,
    output,
    rid,
    *,
    headers=None,
    salt=None,
    timeout=600,
    token_ids=True,
    route_ack=None,
):
    start = time.monotonic()
    first = last = None
    usage = None
    done = False
    row = {"request_id": rid, "status": "FAILED", "start": start, "output_events": []}
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output,
        "min_tokens": output,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "request_id": rid,
    }
    if token_ids:
        body["return_token_ids"] = True
    if salt is not None:
        body["cache_salt"] = salt
    try:
        async with asyncio.timeout(timeout):
            async with client.stream(
                "POST",
                url.rstrip("/") + "/v1/completions",
                json=body,
                headers={**(headers or {}), "X-Request-Id": rid},
            ) as response:
                response.raise_for_status()
                if route_ack is not None:
                    selected = response.headers.get("X-DSA-Selected-Rank")
                    if (
                        not selected
                        or not selected.isascii()
                        or not selected.isdecimal()
                    ):
                        raise ValueError(
                            "missing or invalid X-DSA-Selected-Rank, check vLLM hook and middleware"
                        )
                    route_ack.set_result(int(selected))
                rank = response.headers.get("X-PD-Decode-Rank")
                if rank is not None:
                    row["decode_rank"] = int(rank)
                async for raw in events(response):
                    if raw == "[DONE]":
                        done = True
                        continue
                    obj = json.loads(raw)
                    if obj.get("error"):
                        raise ValueError(str(obj["error"]))
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices", [])
                    ids = choices[0].get("token_ids") if choices else None
                    if (
                        isinstance(ids, list)
                        and ids
                        and all(type(t) is int for t in ids)
                    ):
                        row["output_events"].append([time.monotonic(), len(ids)])
                    if has_output(obj):
                        now = time.monotonic()
                        last = now
                        if first is None:
                            first = now
        if (
            not done
            or not usage
            or usage.get("prompt_tokens") != len(prompt)
            or usage.get("completion_tokens") != output
        ):
            raise ValueError(
                f"incomplete SSE/usage mismatch: done={done}, usage={usage}"
            )
        if first is None:
            raise ValueError("stream contains no generated output")
        row.update(status="PASSED", usage=usage)
    except asyncio.CancelledError:
        row["error"] = "CancelledError: request cancelled"
        raise
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        end = time.monotonic()
        row.update(
            end=end,
            client_e2e_ms=(end - start) * 1000,
            client_ttft_ms=(first - start) * 1000 if first is not None else None,
            client_tpot_ms=(last - first) * 1000 / (output - 1)
            if first is not None and output > 1
            else None,
        )
    return row
