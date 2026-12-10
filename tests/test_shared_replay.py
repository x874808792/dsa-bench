import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from dsa_bench import plan
from dsa_bench.cli import main
from dsa_bench.config import load
from test_cli_live import Handler
from test_unified import sse
from test_varlen import setup_case


def source_plan(config, path, legacy):
    samples = sorted(plan.candidates(config), key=lambda r: r["dataset_row"])
    rows = []
    for i, index in enumerate([4, 2, 1, 3]):
        row = dict(samples[index], target_rank=i % 2, rank_order=i // 2)
        if legacy:
            del row["dataset_row"]
        rows.append(row)
    totals = [
        sum(len(r["prompt_token_ids"]) + r["output_tokens"] for r in rows[k::2])
        for k in (0, 1)
    ]
    header = dict(
        **plan.signature(config),
        requests_by_rank=[2, 2],
        reserved_tokens_by_rank=totals,
        dataset_seed=123,
    )
    plan.write(path, dict(**header, plan_hash=plan.plan_hash(header, rows)), rows)
    return rows


@pytest.mark.parametrize("legacy", [True, False])
def test_shared_replay(tmp_path, capsys, legacy):
    calls = []
    prefixes = {}

    class Tracking(Handler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rank = int(self.headers["X-data-parallel-rank"])
            prompt, salt = body["prompt"], body["cache_salt"]
            assert prompt == list(range(len(prompt)))
            warm = "-W" in body["request_id"]
            key = rank, salt
            if warm:
                assert body["max_tokens"] == 1
                prefixes[key] = prompt
            cached = len(prompt) if prefixes[key][: len(prompt)] == prompt else 0
            calls.append((warm, rank, len(prompt), salt))
            raw = sse(body, cached).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Tracking) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = setup_case(tmp_path, server.server_port)
            config = load(cfg)
            a = tmp_path / "a.plan"
            original = source_plan(config, a, legacy)
            if not legacy:
                (tmp_path / "data.jsonl").unlink()
            b = tmp_path / "b.jsonl"
            b.write_text(
                "\n\n".join(
                    json.dumps(dict(sample_id=f"B{i}", question=list(range(10 + i))))
                    for i in range(15)
                )
            )
            source = a
            for extra in (["--replay-dataset", str(b)], []):
                calls.clear()
                assert (
                    main(
                        [
                            "run",
                            "--config",
                            str(cfg),
                            "--json",
                            "--replay-plan",
                            str(source),
                            *extra,
                        ]
                    )
                    == 0
                )
                report = Path(json.loads(capsys.readouterr().out)["cases"][0]["report"])
                summary = json.loads(report.read_text())
                assert summary["apc"]["verified"]
                stats = summary["warmup_stats"]
                assert (stats["requests"], stats["input_tokens"]) == (2, 27)
                assert sorted((rank, n) for warm, rank, n, _ in calls if warm) == [
                    (0, 14),
                    (1, 13),
                ]
                assert len(calls) == 6 and all(item[0] for item in calls[:2])
                assert len({c[3] for c in calls}) == 2
                current = report.parent / "plan.jsonl"
                header, rows = plan.replay(config, current)
                assert (
                    header["source_plan_hash"]
                    == json.loads(a.read_text().splitlines()[0])["plan_hash"]
                )
                for old, new in zip(original, rows, strict=True):
                    for key in (
                        "sample_id",
                        "target_rank",
                        "rank_order",
                        "output_tokens",
                    ):
                        assert old[key] == new[key]
                    assert new["prompt_token_ids"] == list(
                        range(len(old["prompt_token_ids"]))
                    )
                if not extra:
                    assert current.read_bytes() == source.read_bytes()
                source = current
                b.unlink(missing_ok=True)
                (tmp_path / "data.jsonl").unlink(missing_ok=True)
        finally:
            server.shutdown()
            thread.join()


def test_reject_bad_replacements(tmp_path):
    cfg = load(setup_case(tmp_path))
    path = tmp_path / "a.plan"
    source_plan(cfg, path, False)
    b = tmp_path / "b.jsonl"
    for ids, error in [
        ([], "missing row"),
        ([[9]] * 5, "length mismatch"),
        ([[i] * (10 + i) for i in range(5)], "not a token prefix"),
    ]:
        b.write_text("\n".join(json.dumps(dict(question=p)) for p in ids))
        header, rows = plan.replay(cfg, path)
        with pytest.raises(ValueError, match=error):
            _, rows = plan.substitute_dataset(cfg, header, rows, b)
            plan.longest_prefix_indices(rows)
