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


def setup_case(tmp, port=9000):
    raw = template("native-apc")
    raw["topology"]["mixed"].update(dp=2, url=f"http://127.0.0.1:{port}")
    raw["data"] = dict(
        source="jsonl", path="data.jsonl", length_policy="preserve", dataset_seed=123
    )
    raw["test"] = dict(batch=[2], output_range=dict(min=3, max=20), max_model_len=400)
    raw["metrics"] = {"mtp_urls": []}
    raw["apc"] = {"max_uncached": 0}
    cfg = tmp / "bench.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    (tmp / "data.jsonl").write_text(
        "\n".join(
            json.dumps(dict(sample_id=str(i), prompt_token_ids=[10] * (10 + i)))
            for i in [*range(12), 400]
        )
    )
    return cfg


def test_plans(tmp_path):
    cfg = setup_case(tmp_path)
    c = load(cfg)
    header, rows = plan.generate(c, 2)
    assert (header, rows) == plan.generate(c, 2)
    assert header["eligible_rows"] == 12 and header["dataset_rows"] == 13
    assert [r["target_rank"] for r in rows] == [0, 0, 1, 1]
    assert len({r["sample_id"] for r in rows}) == 4
    other = plan.generate(load(cfg, {"dataset_seed": 456}), 2)[1]
    assert [r["sample_id"] for r in other] != [r["sample_id"] for r in rows]
    path = tmp_path / "plan.jsonl"
    plan.write(path, header, rows)
    assert plan.replay(c, 2, path) == (header, rows)
    path.write_text(path.read_text().replace('"target_rank":0', '"target_rank":1', 1))
    with pytest.raises(ValueError, match="hash"):
        plan.replay(c, 2, path)
    with pytest.raises(ValueError, match="eligible"):
        plan.generate(c, 7)


def test_cli_replay_and_routing(tmp_path, capsys):
    class Tracking(Handler):
        calls = []
        seen = set()

        def do_POST(self):
            self.calls.append(
                (self.headers["X-data-parallel-rank"], self.headers["X-Request-Id"])
            )
            super().do_POST()

    with ThreadingHTTPServer(("127.0.0.1", 0), Tracking) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = str(setup_case(tmp_path, server.server_port))
            saved = tmp_path / "saved.jsonl"
            assert main(["plan", "--config", cfg, "--out", str(saved)]) == 0
            capsys.readouterr()
            salts = set()
            for extra in ([], ["--replay-plan", str(saved)]):
                if extra:
                    (tmp_path / "data.jsonl").unlink()
                Tracking.calls.clear()
                assert main(["run", "--config", cfg, "--json", *extra]) == 0
                index = json.loads(capsys.readouterr().out)
                report = Path(index["cases"][0]["report"])
                summary = json.loads(report.read_text())
                assert (report.parent / "plan.jsonl").read_bytes() == saved.read_bytes()
                planned = [
                    json.loads(line) for line in saved.read_text().splitlines()[1:]
                ]
                assert len(Tracking.calls) == 8
                for j, (rank, rid) in enumerate(Tracking.calls):
                    tag = rid.split("-")[-1]
                    assert tag[0] == ("W" if j < 4 else "M")
                    assert int(rank) == planned[int(tag[1:])]["target_rank"]
                assert summary["apc"]["verified"]
                assert all(row["uncached_sum"] == 0 for row in summary["ranks"])
                assert len(Tracking.seen - salts) == 4
                salts.update(Tracking.seen)
                for row in summary["requests"]:
                    slot = planned[int(row["request_id"].split("-M")[-1])]
                    assert row["usage"]["completion_tokens"] == slot["output_tokens"]
        finally:
            server.shutdown()
            thread.join()
