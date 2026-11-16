#!/usr/bin/env python3
"""V4 minimal MooncakeConnectorV1 PD E2E test for vLLM-Ascend v0.30.0rc2.

P0: http://141.62.38.12:8090 (engine 1, DP1/TP2)
D0: http://141.62.38.24:8090 (engine 3, DP rank 0/TP1)
D1: http://141.62.38.24:8091 (engine 3, DP rank 1/TP1)

The two cases run sequentially. Each request is prefilled on P0, then the
P-generated kv_transfer_params are forwarded unchanged to the selected D.
"""
import json
import os
import sys
import uuid
import urllib.error
import urllib.request

# Internal P/D endpoints must bypass HTTP_PROXY/HTTPS_PROXY. Python urllib's
# NO_PROXY handling may not recognize CIDR entries such as 141.62.0.0/16.
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

P0 = os.getenv("P_BASE_URL", "http://141.62.38.12:8090").rstrip("/")
D0 = os.getenv("D0_BASE_URL", "http://141.62.38.24:8090").rstrip("/")
D1 = os.getenv("D1_BASE_URL", "http://141.62.38.24:8091").rstrip("/")
MODEL = os.getenv("SERVED_MODEL_NAME", "glm")
API_KEY = os.getenv("API_KEY", "EMPTY")
TIMEOUT = int(os.getenv("E2E_TIMEOUT_SECONDS", "900"))
DECODE_MAX_TOKENS = int(os.getenv("E2E_DECODE_MAX_TOKENS", "256"))

def post_json(url, payload=None, request_id=None):
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode()
        headers["Content-Type"] = "application/json"
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    if request_id:
        headers["X-Request-Id"] = request_id
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if payload is not None else "GET")
    try:
        with DIRECT_OPENER.open(req, timeout=TIMEOUT) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {body[:6000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error {url}: {exc}") from exc

def count_ids(value):
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return 1
    if isinstance(value, (list, tuple)):
        return sum(count_ids(x) for x in value)
    return 0

def summarize_groups(value):
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for i, group in enumerate(value):
        ids = list(group) if isinstance(group, (list, tuple)) else ([] if group is None else [group])
        out.append({"group": i, "count": len(ids), "first_ids": ids[:12]})
    return out

def _content_to_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]).strip())
        return "\n".join(part for part in parts if part)
    return ""


def get_response_fields(resp):
    """Read both standard OpenAI content and GLM reasoning fields."""
    choices = resp.get("choices") or []
    if not choices:
        return "", "", None

    choice = choices[0]
    msg = choice.get("message") or {}
    content = _content_to_text(msg.get("content"))

    # GLM/vLLM deployments may expose this as `reasoning`; some versions
    # expose `reasoning_content`. Keep it separate from final assistant content.
    reasoning = (
        _content_to_text(msg.get("reasoning"))
        or _content_to_text(msg.get("reasoning_content"))
    )

    if not content and choice.get("text"):
        content = str(choice["text"]).strip()

    return content, reasoning, choice.get("finish_reason")

def check_endpoint(name, base):
    resp = post_json(base + "/v1/models")
    models = [x.get("id") for x in resp.get("data", [])]
    print(f"[ENDPOINT OK] {name}: {base}; models={models}")
    if MODEL not in models:
        raise RuntimeError(f"{name} does not advertise model {MODEL!r}: {models}")

def run_case(rank, d_url):
    rid = f"moonvc-e2e-{rank}-{uuid.uuid4().hex[:12]}"
    marker = f"{rank}_DECODE_OK"
    context = " ".join(f"{rank}_unique_context_{i:04d}" for i in range(320))
    prompt = (
        f"Isolated Mooncake PD transfer test for {rank}. "
        f"Context: {context}. Read it and reply exactly {marker}."
    )
    original = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": DECODE_MAX_TOKENS,
        "stream": False,
    }

    # Match build_prefill_request() in vLLM-Ascend v0.30.0rc2.
    p_payload = dict(original)
    p_payload.update({
        "max_tokens": 1,
        "min_tokens": 1,
        "stream": False,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        },
    })

    print("\n" + "=" * 80)
    print(f"[CASE] {rank}; request_id={rid}; P0={P0}; D={d_url}", flush=True)
    print("[1/2] Prefill on fixed P0 ...", flush=True)
    p_resp = post_json(P0 + "/v1/chat/completions", p_payload, rid)
    kv = p_resp.get("kv_transfer_params")
    if not isinstance(kv, dict):
        raise RuntimeError(
            "P0 response lacks top-level kv_transfer_params; "
            f"response keys={list(p_resp.keys())}; "
            f"preview={json.dumps(p_resp, ensure_ascii=False)[:2500]}"
        )

    required = ("remote_engine_id", "remote_request_id", "remote_host",
                "remote_port", "remote_block_ids")
    missing = [k for k in required if kv.get(k) is None]
    if missing:
        raise RuntimeError(f"P0 kv_transfer_params missing: {missing}")

    p_engine = str(kv["remote_engine_id"])
    p_reqid = str(kv["remote_request_id"])
    p_port = int(kv["remote_port"])
    nblocks = count_ids(kv["remote_block_ids"])
    print("[P KV METADATA]")
    for key in ("remote_engine_id", "remote_request_id", "remote_host",
                "remote_port", "remote_ptp_size", "remote_block_size",
                "num_prompt_blocks"):
        print(f"  {key}: {kv.get(key)}")
    print(f"  total_remote_blocks: {nblocks}")
    print("  remote_block_groups:",
          json.dumps(summarize_groups(kv["remote_block_ids"]), ensure_ascii=False))

    # Do not compare the runtime engine ID with the literal config value.
    # Mooncake returns the full runtime ID (for example "1-<uuid>"), not
    # necessarily the raw kv_transfer_config.engine_id string ("1").
    # Forward this exact value to D; D's connector validates it against its
    # own local engine ID during the KV transfer handshake.
    if not p_engine.strip():
        raise RuntimeError("P returned an empty remote_engine_id")

    if p_port != 30100:
        raise RuntimeError(f"Expected P KV port base 30100, got {p_port}")
    if nblocks <= 0:
        raise RuntimeError("P returned zero remote KV blocks; no valid transfer test")
    if not p_reqid.strip():
        raise RuntimeError("P returned an empty remote_request_id")

    # vLLM generates an internal request ID from X-Request-Id. The P-side
    # remote_request_id can therefore look like
    # "chatcmpl-<client-id>-<suffix>" and is not expected to equal `rid`.
    # Keep the P-generated remote_request_id inside kv_transfer_params
    # unchanged; use `rid` only as the client correlation header on both calls.
    print("  client_request_id      =", rid)
    print("  p_internal_request_id  =", p_reqid)
    if kv.get("remote_ptp_size") is not None and int(kv["remote_ptp_size"]) != 2:
        raise RuntimeError(f"Expected remote_ptp_size=2, got {kv['remote_ptp_size']}")

    # Preserve P's transfer metadata exactly; only attach it to the original D request.
    d_payload = dict(original)
    d_payload["kv_transfer_params"] = kv
    print(f"[2/2] Decode on {rank}; forwarding P metadata unchanged ...", flush=True)
    d_resp = post_json(d_url + "/v1/chat/completions", d_payload, rid)
    content, reasoning, finish = get_response_fields(d_resp)
    usage = d_resp.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)

    if not content and not reasoning and completion_tokens <= 0:
        raise RuntimeError(
            f"{rank} returned no assistant content/reasoning and no completion tokens: "
            f"{json.dumps(d_resp, ensure_ascii=False)[:3000]}"
        )

    print(f"[DECODE RESPONSE RECEIVED] {rank}")
    print("  response_id:", d_resp.get("id"))
    print("  finish_reason:", finish)
    print("  usage:", json.dumps(usage, ensure_ascii=False))
    if content:
        print("  assistant_content:", content)
    else:
        print("  assistant_content: <empty/null>")
    if reasoning:
        print("  reasoning:", reasoning[:2000])
    else:
        print("  reasoning: <empty/null>")

    if not content and reasoning:
        print(
            "[WARNING] D returned reasoning tokens but no final assistant content. "
            "This is not an empty HTTP response; inspect finish_reason and token limit."
        )
    if finish == "length":
        print(
            f"[WARNING] Decode stopped at max_tokens={DECODE_MAX_TOKENS}. "
            "Increase E2E_DECODE_MAX_TOKENS if a final answer is required."
        )
    if marker not in content:
        print(
            f"[WARNING] Final assistant content does not contain {marker!r}. "
            "This does not by itself indicate KV transfer failure."
        )

    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    created = (usage.get("prompt_tokens_details") or {}).get("created_cache_tokens")
    if cached is not None or created is not None:
        print(
            "  prompt_cache_metrics:",
            json.dumps({
                "cached_tokens": cached,
                "created_cache_tokens": created,
                "prompt_tokens": usage.get("prompt_tokens"),
            }, ensure_ascii=False),
        )
        print(
            "  note: cache metrics support the KV-reuse interpretation, "
            "but Mooncake success must still be confirmed from P/D transfer logs."
        )

    status = "decode_completed_with_content" if content else "decode_response_reasoning_only"
    print(f"[CASE RESULT] {rank}: {status}; request_id={rid}; source_blocks={nblocks}")
    return {
        "rank": rank,
        "status": status,
        "request_id": rid,
        "source_blocks": nblocks,
        "remote_engine_id": p_engine,
        "remote_host": kv["remote_host"],
        "remote_port": p_port,
        "block_groups": summarize_groups(kv["remote_block_ids"]),
        "finish_reason": finish,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached,
        "created_cache_tokens": created,
        "assistant_content": content,
        "reasoning": reasoning[:2000],
    }

def main():
    print("MooncakeConnectorV1 PD E2E test")
    print("P0:", P0, "D0:", D0, "D1:", D1, "model:", MODEL)
    print("Decode max_tokens:", DECODE_MAX_TOKENS)
    check_endpoint("P0", P0)
    check_endpoint("D0", D0)
    check_endpoint("D1", D1)
    results = [
        run_case("D0", D0),
        run_case("D1", D1),
    ]
    print("\nALL CASES COMPLETED; inspect P/D logs to confirm Mooncake transfer success.")
    print(json.dumps(results, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise

