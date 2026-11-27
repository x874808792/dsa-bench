import json
from pathlib import Path
import pytest
from dsa_bench.mooncake.report import offsets, report
from dsa_bench.mooncake.patch import instrument
from dsa_bench.trace_modes import trace_scenarios


def events(case):
    rid = case + "-M0"
    remote = {"remote_request_id": rid + "-P", "remote_engine_id": "engine"}
    route = dict(
        schema=1,
        stream_id="proxy",
        seq=1,
        ns=0,
        run_id="session",
        event="proxy_route",
        request_id=rid,
        **remote,
    )
    result = [route]
    for i, name in enumerate(
        (
            "receive_begin",
            "enqueue",
            "task_begin",
            "metadata_cache",
            "prepare_begin",
            "prepare_end",
            "read_begin",
            "read_end",
            "notify_begin",
            "notify_end",
            "notify_result",
            "pull_done",
            "task_end",
            "ready",
            "reported",
        ),
        1,
    ):
        e = dict(
            schema=1,
            run_id="session",
            stream_id="worker",
            seq=i,
            ns=i * 1000000,
            event=name,
            request_id="internal",
            **remote,
        )
        if 2 <= i <= 13:
            e["task_id"] = "task"
        if name.startswith("notify"):
            e.update(notify_id="n", ok=True)
        if name == "metadata_cache":
            e["hit"] = True
        if name == "read_begin":
            e["bytes"] = 65536
        if name == "receive_begin":
            e.update(dp_rank_local=0, tp_rank=0, pp_rank=0)
        result.append(e)
    return result


def test_case_capture_and_offline_replay(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    p = live / "mooncake-worker.jsonl"
    p.write_text('{"other":"earlier case"}\n')
    baseline = offsets([live])
    with p.open("a") as out:
        for e in events("case"):
            print(json.dumps(e), file=out)
    window = tmp_path / "window"
    r = report([live], "case", 1, baseline=baseline, window=window)
    assert r == report([window, window / "window-0.jsonl"], "case", 1)
    assert r["status"] == "COLLECTED"
    g = r["scenarios"]["mooncake-receive"]
    assert g["spans_ms"]["kv_read_sum_ms"]["mean"] == 1
    assert g["bytes"] == {"D": 65536}
    assert r["kv_receive_total_ms"]["mean"] == 13
    assert report([window], "different", 1)["status"] == "UNAVAILABLE"
    assert report([window], "case", 2)["status"] == "PARTIAL"


def test_missing_read_and_ambiguous_route_excluded(tmp_path):
    es = events("case")
    p = tmp_path / "mooncake-events.jsonl"
    for rows in (
        [e for e in es if e["event"] != "read_end"],
        es + [dict(es[0], seq=2, request_id="case-M1")],
    ):
        p.write_text("".join(json.dumps(e) + "\n" for e in rows))
        r = report([p], "case", 1)
        assert r["status"] == "PARTIAL"
        assert r["kv_receive_total_ms"]["count"] == 0


def test_install_checks_version_and_mode(tmp_path):
    assert trace_scenarios("mooncake-receive") == ("mooncake-receive",)
    with pytest.raises(ValueError):
        trace_scenarios(["mooncake-receive", "pd-main-store"])
    with pytest.raises(ValueError, match="verified RC2"):
        instrument(Path("unused"), "unrecognized connector")
