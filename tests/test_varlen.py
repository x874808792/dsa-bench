import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from dsa_bench import plan
from dsa_bench.cli import main
from dsa_bench.config import load, template
from test_cli_live import Handler
from test_unified import sse


def setup_case(tmp, port=9000):
    raw = template("native-apc")
    raw["topology"]["mixed"].update(dp=2, url=f"http://127.0.0.1:{port}")
    raw["data"] = dict(
        source="jsonl", path="data.jsonl", length_policy="preserve", dataset_seed=123
    )
    raw["test"] = dict(
        rank_token_budget=75, output_range=dict(min=3, max=6), max_model_len=400
    )
    raw["metrics"] = {"mtp_urls": []}
    raw["apc"] = {"max_uncached": 0}
    cfg = tmp / "bench.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    (tmp / "data.jsonl").write_text(
        "\n".join(
            json.dumps(dict(sample_id=str(i), question=[i] * (10 + i)))
            for i in range(15)
        )
    )
    return cfg


def test_seeds_and_config(tmp_path):
    cfg = setup_case(tmp_path)
    rows = list(plan.candidates(load(cfg)))
    assert rows == list(plan.candidates(load(cfg)))
    assert rows != list(plan.candidates(load(cfg, {"dataset_seed": 1})))
    with pytest.raises(ValueError, match="remove test.batch"):
        load(cfg, {"batch": 8})


@pytest.mark.parametrize("kvaf", [False, True])
def test_live_budget_and_replay(tmp_path, monkeypatch, capsys, kvaf):
    monkeypatch.delenv("DSA_BENCH_ROUTE_DIR", raising=False)

    class Tracking(Handler):
        warm_ranks = {}
        cache = set()
        calls = []

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rid, salt = body["request_id"], body["cache_salt"]
            rank_header = self.headers.get("X-data-parallel-rank")
            if rank_header is None:
                route = json.loads(self.headers["X-DSA-Allowed-Ranks"])
                assert route["dp"] == 2
                rank = max(route["eligible"])
                self.warm_ranks[body["prompt"][0]] = rank
            else:
                rank = int(rank_header)
                assert self.warm_ranks[body["prompt"][0]] == rank
            cached = len(body["prompt"]) if (salt, rank) in self.cache else 0
            self.cache.add((salt, rank))
            self.calls.append((rank_header, rid))
            raw = sse(body, cached).encode()
            self.send_response(200)
            if rank_header is None:
                self.send_header("X-DSA-Selected-Rank", str(rank))
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Tracking) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = setup_case(tmp_path, server.server_port)
            if kvaf:
                raw = yaml.safe_load(cfg.read_text())
                raw["test"].pop("rank_token_budget")
                raw["test"]["kvaf_budget"] = dict(
                    available_kv_gib=[0.016, 0.024], kvaf_resident_kv=32, kvaf_hot_kv=8
                )
                cfg.write_text(yaml.safe_dump(raw))
            for args in ([], ["--replay-plan", str(tmp_path / "saved.jsonl")]):
                if args:
                    (tmp_path / "data.jsonl").unlink()
                Tracking.calls.clear()
                assert main(["run", "--config", str(cfg), "--json", *args]) == 0
                report = Path(json.loads(capsys.readouterr().out)["cases"][0]["report"])
                summary = json.loads(report.read_text())
                path = report.parent / "plan.jsonl"
                header, rows = plan.replay(load(cfg), path)
                if kvaf:
                    from dsa_bench.reporting import render

                    assert header["requests_by_rank"] == [2, 3]
                    assert summary["kvaf_summary"] == header["kvaf_summary"]
                    assert "预计 HBM" in render(summary, True)
                assert len(Tracking.calls) == 2 * len(rows)
                assert summary["apc"]["verified"]
                assert summary["client"]["mean_input_tokens"] == sum(
                    len(r["prompt_token_ids"]) for r in rows
                ) / len(rows)
                assert summary["client"]["mean_output_tokens"] == sum(
                    r["output_tokens"] for r in rows
                ) / len(rows)
                for rank in range(2):
                    reserved = sum(
                        len(r["prompt_token_ids"]) + r["output_tokens"]
                        for r in rows
                        if r["target_rank"] == rank
                    )
                    assert 0 < reserved == header["reserved_tokens_by_rank"][rank]
                    if not kvaf:
                        assert reserved <= 75
                saved = tmp_path / "saved.jsonl"
                if args:
                    assert path.read_bytes() == saved.read_bytes()
                else:
                    saved.write_bytes(path.read_bytes())
        finally:
            server.shutdown()
            thread.join()


def test_budget_overflow_replay(tmp_path):
    c = load(setup_case(tmp_path))
    rows = [
        dict(
            sample_id="large",
            prompt_token_ids=[11] * 74,
            output_tokens=3,
            target_rank=0,
            rank_order=0,
        )
    ]
    header = dict(
        **plan.signature(c), requests_by_rank=[1, 0], reserved_tokens_by_rank=[77, 0]
    )
    path = tmp_path / "over.jsonl"
    plan.write(path, dict(**header, plan_hash=plan.plan_hash(header, rows)), rows)
    with pytest.raises(ValueError, match="exceeds"):
        plan.replay(c, path)


def test_router_install_restore(tmp_path):
    from dsa_bench.budget_route import EDITS, patch

    # Minimal source containing the three upstream statements and indentation.
    path = tmp_path / "router.py"
    source = (
        "def select(self):\n        if True:\n"
        + EDITS[0][0]
        + "            for idx in range(2):\n"
        + EDITS[1][0]
        + EDITS[2][0]
    )
    path.write_text(source)
    patch(path)
    installed = path.read_text()
    patch(path)
    assert installed == path.read_text()
    patch(path, restore=True)
    assert path.read_text() == source
    path.write_text(source.replace(EDITS[1][0], "                pass\n"))
    with pytest.raises(ValueError, match="unsupported"):
        patch(path)
