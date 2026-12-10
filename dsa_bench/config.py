"""One validated, immutable-on-disk configuration for every workflow."""

from __future__ import annotations
import copy
import math
from pathlib import Path
from urllib.parse import urlparse
import yaml
from .trace_modes import trace_scenarios

SCENARIOS = ("native-apc", "mooncake-barrier", "mooncake-lb", "kvaf-barrier", "kvaf-lb")
FIELDS = {
    "": {
        "version",
        "scenario",
        "model",
        "tokenizer",
        "api_key_env",
        "topology",
        "proxy",
        "barrier",
        "data",
        "test",
        "metrics",
        "trace",
        "results",
        "apc",
    },
    "topology": {"mixed", "prefill", "decode"},
    "role": {
        "host",
        "port",
        "dp",
        "tp",
        "pp",
        "url",
        "urls",
        "routing",
        "max_model_len",
    },
    "proxy": {"url", "bind"},
    "barrier": {"url", "bind", "token_file"},
    "data": {
        "source",
        "path",
        "text_field",
        "seed",
        "length_policy",
        "dataset_seed",
    },
    "test": {
        "input",
        "output",
        "batch",
        "concurrency",
        "requests",
        "timeout",
        "repeat",
        "rank_token_budget",
        "kvaf_budget",
        "output_range",
        "max_model_len",
    },
    "metrics": {"trim", "mtp_urls", "token_ids"},
    "apc": {"max_uncached"},
    "trace": {"mode", "directory", "paths"},
}
DEFAULTS = {
    "version": 1,
    "scenario": "native-apc",
    "model": "glm",
    "api_key_env": "OPENAI_API_KEY",
    "data": {
        "source": "synthetic",
        "seed": 1024,
        "length_policy": "exact",
        "text_field": "prompt",
    },
    "test": {"input": [8192], "output": [1024], "timeout": 600, "repeat": 1},
    "metrics": {"trim": 0.1, "mtp_urls": [], "token_ids": True},
    "trace": {"mode": "off", "directory": ".bench/trace", "paths": []},
    "apc": {"max_uncached": 512},
    "results": "results",
    "proxy": {},
    "barrier": {},
    "topology": {},
}


def _keys(obj, section):
    if not isinstance(obj, dict):
        raise ValueError(f"{section or 'config'} must be a mapping")
    unknown = set(obj) - FIELDS[section]
    if unknown:
        raise ValueError(f"unknown {section or 'config'} keys: {sorted(unknown)}")


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}: expected positive integer")
    return value


def url(value):
    p = urlparse(str(value))
    if (
        p.scheme not in ("http", "https")
        or not p.hostname
        or p.username
        or p.password
        or p.query
        or p.fragment
        or p.path not in ("", "/")
    ):
        raise ValueError(f"expected base HTTP(S) URL without credentials/path: {value}")
    try:
        p.port
    except ValueError as exc:
        raise ValueError("invalid URL port") from exc
    return str(value).rstrip("/")


def sequence(value, name):
    if isinstance(value, str):
        value = [int(x) for x in value.split(",")]
    if type(value) is int:
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name}: nonempty integer list required")
    for x in value:
        positive(x, name)
    if len(set(value)) != len(value):
        raise ValueError(f"{name}: duplicates")
    return value


def endpoints(role):
    if "urls" in role:
        return [url(u) for u in role["urls"]]
    if "url" in role:
        return [url(role["url"])]
    return [url(f"http://{role['host']}:{role['port'] + i}") for i in range(role["dp"])]


def load(path="bench.yaml", overrides=None):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    _keys(raw, "")
    c = copy.deepcopy(DEFAULTS)
    for k, v in raw.items():
        if k in DEFAULTS and isinstance(DEFAULTS[k], dict):
            _keys(v, k)
            c[k].update(v)
        else:
            c[k] = v
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if k in ("scenario", "results"):
            c[k] = v
        elif k == "dataset_seed":
            c["data"][k] = v
        elif k == "trim":
            c["metrics"]["trim"] = v
        else:
            c["test"][k] = v
    if c["version"] != 1:
        raise ValueError("unsupported config version")
    if c["scenario"] not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    barrier = c["scenario"].endswith("-barrier")
    lb = c["scenario"].endswith("-lb")
    variable = c["data"]["length_policy"] == "preserve"
    if not variable:
        c["test"].setdefault("concurrency" if lb else "batch", [1])
    if lb:
        c["test"].setdefault("requests", 128)
    if lb and "batch" in c["test"]:
        raise ValueError(
            "load balance uses concurrency, not per-rank batch; remove test.batch"
        )
    if not lb and any(k in c["test"] for k in ("concurrency", "requests")):
        raise ValueError("APC/barrier use batch, not concurrency/requests")
    length_keys = ("input", "output")
    if variable:
        if c["scenario"] != "native-apc" or c["data"]["source"] != "jsonl":
            raise ValueError("preserve requires native-apc and JSONL")
        if any(
            k in raw.get("test", {}) or (overrides or {}).get(k) is not None
            for k in length_keys
        ):
            raise ValueError("remove fixed input/output when using preserve")
        for key in length_keys:
            del c["test"][key]
        length_keys = ()
        limits = c["test"].get("output_range")
        if not isinstance(limits, dict) or set(limits) != {"min", "max"}:
            raise ValueError("output_range requires min and max")
        if positive(limits["min"], "output min") > positive(
            limits["max"], "output max"
        ):
            raise ValueError("output_range min exceeds max")
        role_limit = c["topology"].get("mixed", {}).get("max_model_len")
        limit = positive(c["test"].get("max_model_len", role_limit), "max_model_len")
        if limits["max"] >= limit or (role_limit is not None and limit > role_limit):
            raise ValueError("invalid context budget for output_range")
        c["test"]["max_model_len"] = limit
        if type(c["data"].setdefault("dataset_seed", 1024)) is not int:
            raise ValueError("dataset_seed requires an integer")
        if "kvaf_budget" in c["test"]:
            if "rank_token_budget" in c["test"]:
                raise ValueError(
                    "choose exactly one of kvaf_budget and rank_token_budget"
                )
        else:
            positive(c["test"].get("rank_token_budget"), "rank_token_budget")
        if "batch" in c["test"]:
            raise ValueError("remove test.batch / --batch for token-budget warmup")
        if c["topology"]["mixed"].get("routing") != "header":
            raise ValueError(
                "budget warmup needs a shared internal DP endpoint (routing: header)"
            )
    elif (
        "output_range" in c["test"]
        or "max_model_len" in c["test"]
        or "dataset_seed" in c["data"]
        or "rank_token_budget" in c["test"]
        or "kvaf_budget" in c["test"]
    ):
        raise ValueError("variable-length options require length_policy: preserve")
    for key in (
        *length_keys,
        *([] if variable else ["concurrency" if lb else "batch"]),
    ):
        c["test"][key] = sequence(c["test"][key], key)
    for key in ("repeat", *(["requests"] if lb else [])):
        positive(c["test"][key], key)
    timeout = c["test"]["timeout"]
    if (
        type(timeout) not in (float, int)
        or not math.isfinite(timeout)
        or not 1 <= timeout <= 86400
    ):
        raise ValueError("timeout must be 1..86400 seconds")
    if type(c["apc"]["max_uncached"]) is not int or c["apc"]["max_uncached"] < 0:
        raise ValueError("apc.max_uncached must be nonnegative integer")
    if type(c["metrics"]["token_ids"]) is not bool:
        raise ValueError("metrics.token_ids must be boolean")
    trim = c["metrics"]["trim"]
    if type(trim) not in (float, int) or not math.isfinite(trim) or not 0 <= trim < 0.5:
        raise ValueError("metrics.trim must be [0,0.5)")
    roles = ("mixed",) if c["scenario"] == "native-apc" else ("prefill", "decode")
    for name in roles:
        r = c["topology"].get(name)
        if r is None:
            raise ValueError(f"topology.{name} is required")
        _keys(r, "role")
        r.setdefault("tp", 1)
        r.setdefault("pp", 1)
        r.setdefault("routing", "endpoints")
        for k in ("dp", "tp", "pp"):
            positive(r.get(k), f"{name}.{k}")
        if r["routing"] not in ("endpoints", "header"):
            raise ValueError("routing must be endpoints or header")
        forms = sum(("urls" in r, "url" in r, "host" in r or "port" in r))
        if forms != 1:
            raise ValueError(f"{name}: use exactly one of urls, url, host+port")
        if "urls" in r and (not isinstance(r["urls"], list) or not r["urls"]):
            raise ValueError("urls must be nonempty list")
        if "host" in r or "port" in r:
            if not isinstance(r.get("host"), str) or not r["host"]:
                raise ValueError("host required")
            positive(r.get("port"), "port")
            if r["port"] + r["dp"] - 1 > 65535:
                raise ValueError("port range exceeds 65535")
        es = endpoints(r)
        if len(set(es)) != len(es):
            raise ValueError("duplicate endpoints")
        if r["routing"] == "endpoints" and len(es) != r["dp"]:
            raise ValueError("endpoints routing requires one HTTP endpoint per rank")
        if r["routing"] == "header" and (len(es) != 1 or name != "mixed"):
            raise ValueError(
                "header routing is only supported for one Native APC endpoint"
            )
        if "max_model_len" in r:
            positive(r["max_model_len"], "max_model_len")
            if (
                not variable
                and max(c["test"]["input"]) + max(c["test"]["output"])
                > r["max_model_len"]
            ):
                raise ValueError("input + output exceeds declared max_model_len")
    if c["scenario"] != "native-apc":
        c["proxy"]["url"] = url(c["proxy"].get("url", "http://127.0.0.1:1999"))
        if barrier:
            if c["topology"]["prefill"]["dp"] != c["topology"]["decode"]["dp"]:
                raise ValueError("barrier paired routing requires matching P/D DP")
    if barrier:
        c["barrier"]["url"] = url(c["barrier"].get("url", "http://127.0.0.1:1998"))
        for name in roles:
            if c["topology"][name]["tp"] != 1 or c["topology"][name]["pp"] != 1:
                raise ValueError("verified barrier adapter requires TP=PP=1")
    if c["data"]["source"] not in ("synthetic", "jsonl"):
        raise ValueError("data.source must be synthetic or jsonl")
    if c["data"]["length_policy"] not in ("exact", "truncate", "preserve"):
        raise ValueError("length_policy must be exact, truncate or preserve")
    if c["data"]["source"] == "jsonl" and not c["data"].get("path"):
        raise ValueError("data.path required for jsonl")
    selected = trace_scenarios(c["trace"]["mode"])
    c["trace"]["mode"] = list(selected) if selected else "off"
    if selected == ("mooncake-receive",):
        if c["scenario"] != "mooncake-lb":
            raise ValueError("mooncake-receive requires mooncake-lb")
    elif selected and not c["scenario"].startswith("kvaf"):
        raise ValueError("KV trace currently supported only by KVAF adapter")
    for section, key in [
        ("data", "path"),
        ("trace", "directory"),
        ("barrier", "token_file"),
    ]:
        if section == "barrier":
            c[section].setdefault(key, ".bench/barrier.token")
        if c[section].get(key):
            c[section][key] = str((path.parent / c[section][key]).resolve())
    c["trace"]["paths"] = [
        str((path.parent / p).resolve()) for p in c["trace"]["paths"]
    ]
    if "mtp_urls" not in raw.get("metrics", {}):
        c["metrics"]["mtp_urls"] = endpoints(
            c["topology"]["mixed" if c["scenario"] == "native-apc" else "decode"]
        )
    c["metrics"]["mtp_urls"] = [url(u) for u in c["metrics"]["mtp_urls"]]
    c["results"] = str((path.parent / c["results"]).resolve())
    if c.get("tokenizer"):
        c["tokenizer"] = str((path.parent / c["tokenizer"]).resolve())
    c["_config_path"] = str(path)
    if "kvaf_budget" in c["test"]:
        from .budget_cost import normalize

        role = c["topology"]["mixed"]
        if role["tp"] != 1 or role["pp"] != 1:
            raise ValueError("GLM KVAF estimator requires TP1 PP1")
        raw_budget = c["test"]["kvaf_budget"]
        if isinstance(raw_budget, dict) and "pool_file" in raw_budget:
            import json
            from .kvaf_pools import validate

            policy = raw_budget.get("fill_policy", "skip_no_fit")
            if raw_budget.keys() - {"pool_file", "fill_policy"} or policy not in (
                "skip_no_fit",
                "first_no_fit",
            ):
                raise ValueError(
                    "pool_file accepts only fill_policy: skip_no_fit or first_no_fit"
                )
            layout = validate(
                json.loads((path.parent / raw_budget["pool_file"]).read_text()),
                role["dp"],
            )
            if c["test"]["max_model_len"] > layout["max_model_len"]:
                raise ValueError(
                    "test.max_model_len exceeds KVAF service max_model_len"
                )
            c["test"]["kvaf_budget"] = dict(layout=layout, fill_policy=policy)
        else:
            c["test"]["kvaf_budget"] = normalize(raw_budget, role["dp"])
    return c


def template(scenario):
    c = {
        "version": 1,
        "scenario": scenario,
        "model": "glm",
        "tokenizer": "/home/models/glm5-mtp-4l",
    }
    if scenario == "native-apc":
        c["topology"] = {
            "mixed": {
                "url": "http://141.62.38.24:9000",
                "dp": 8,
                "tp": 1,
                "routing": "header",
            }
        }
    else:
        c["topology"] = {
            k: {"host": h, "port": 8300, "dp": 8, "tp": 1}
            for k, h in [("prefill", "141.62.38.12"), ("decode", "141.62.38.24")]
        }
        c["proxy"] = {"url": "http://141.62.38.24:1999"}
        if scenario.endswith("barrier"):
            c["barrier"] = {"url": "http://141.62.38.24:1998"}
    c["data"] = {"source": "synthetic"}
    c["test"] = {"input": [8192], "output": [1024]}
    c["test"].update(
        {"concurrency": [8, 16, 32], "requests": 256}
        if scenario.endswith("-lb")
        else {"batch": [1, 2, 4]}
    )
    c["trace"] = {"mode": "off"}
    return c
