"""Read-only preflight; no expensive model warmup and no guessed capabilities."""

import json
from pathlib import Path
import httpx
from .config import endpoints
from .runtime import deployment_path, digest
from .workflows import api_headers


async def check(c, client=None):
    checks = []

    async def execute(http):
        async def get(base, path, headers=None):
            r = await http.get(
                base + path, headers=headers or api_headers(c), timeout=5
            )
            r.raise_for_status()
            return r

        for role, top in c["topology"].items():
            for endpoint in endpoints(top):
                try:
                    await get(endpoint, "/health")
                    models = (await get(endpoint, "/v1/models")).json().get("data", [])
                    if c["model"] not in [m.get("id") for m in models]:
                        raise ValueError("served model does not match")
                    checks.append({"check": f"{role} {endpoint}", "ok": True})
                except Exception as exc:
                    checks.append(
                        {"check": f"{role} {endpoint}", "ok": False, "reason": str(exc)}
                    )
        if c["scenario"] != "native-apc":
            try:
                route = (await get(c["proxy"]["url"], "/pd/routing")).json()
                expected = (
                    "explicit-endpoint-rank"
                    if c["scenario"].endswith("barrier")
                    else (
                        "least-inflight-pair"
                        if c["scenario"].startswith("kvaf")
                        else "least-inflight"
                    )
                )
                if route.get("policy") != expected:
                    raise ValueError(
                        f"proxy policy must be {expected}; got {route.get('policy')}"
                    )
                if route.get("connector") not in (None, c["scenario"].split("-")[0]):
                    raise ValueError("proxy connector mismatch")
                for role in ("prefill", "decode"):
                    rows = route.get(role, [])
                    if [r.get("url", "").rstrip("/") for r in rows] != endpoints(
                        c["topology"][role]
                    ):
                        raise ValueError(f"{role} routes differ from bench.yaml")
                    if not all(r.get("available") for r in rows):
                        raise ValueError(f"{role} backend unavailable")
                checks.append({"check": "proxy routes/policy", "ok": True})
            except Exception as exc:
                checks.append(
                    {"check": "proxy routes/policy", "ok": False, "reason": str(exc)}
                )
        if c["scenario"].endswith("barrier"):
            try:
                token = Path(c["barrier"]["token_file"]).read_text().strip()
                state = (
                    await get(
                        c["barrier"]["url"],
                        "/state",
                        {"Authorization": "Bearer " + token},
                    )
                ).json()
                dp = c["topology"]["decode"]["dp"]
                if state.get("dp") != dp or set(state.get("nodes", {})) != {
                    str(i) for i in range(dp)
                }:
                    raise ValueError("coordinator DP/registered ranks mismatch")
                epoch = state.get("epoch")
                if epoch and epoch["status"] not in ("COMPLETE", "ABORTED"):
                    raise ValueError("coordinator has an active epoch")
                if epoch and any(
                    n.get("drained_epoch") != epoch["manifest"]["epoch_id"]
                    for n in state["nodes"].values()
                ):
                    raise ValueError(
                        "previous epoch not drained; recover/restart D before test"
                    )
                expected_connector = c["scenario"].split("-")[0]
                for n in state["nodes"].values():
                    cap = n["capacity"]
                    if ("kvaf_rank" in cap) != (expected_connector == "kvaf"):
                        raise ValueError("registered Scheduler connector mismatch")
                    observed = cap.get("benchmark_config_digest")
                    if observed and observed != digest(c):
                        raise ValueError(
                            "D loaded different service config; restart with current config"
                        )
                checks.append(
                    {
                        "check": "barrier registration",
                        "ok": True,
                        "nodes": state["nodes"],
                    }
                )
                if any(
                    "benchmark_config_digest" not in n["capacity"]
                    for n in state["nodes"].values()
                ):
                    checks.append(
                        {
                            "check": "service configuration identity",
                            "ok": True,
                            "warning": "legacy adapter: configuration/trace activation not verified; restart upgraded D for identity checks",
                        }
                    )
            except Exception as exc:
                checks.append(
                    {"check": "barrier registration", "ok": False, "reason": str(exc)}
                )
        if c["trace"]["mode"] != "off":
            try:
                meta = json.loads(deployment_path(c).read_text())
                if meta["config_digest"] != digest(c):
                    raise ValueError("prepare config differs; prepare then restart P/D")
                checks.append(
                    {
                        "check": "trace prepared configuration",
                        "ok": True,
                        "warning": "P-side hook activation and remote file collection require verification; CLI cannot enable tracing in an already-running process",
                    }
                )
            except Exception as exc:
                checks.append(
                    {
                        "check": "trace prepared configuration",
                        "ok": False,
                        "reason": str(exc),
                    }
                )
        return {
            "ok": all(row["ok"] for row in checks),
            "checks": checks,
            "notes": [
                "DP/TP/PP are declared topology unless independently reported by the engine.",
                "APC hit validation occurs during the measured requests; basic health does not prove rank affinity.",
                "Barrier admission performs live capacity checks before release.",
            ],
        }

    if client:
        return await execute(client)
    async with httpx.AsyncClient(trust_env=False) as http:
        return await execute(http)
