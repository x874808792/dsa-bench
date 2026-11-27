import json
from types import SimpleNamespace
from unittest.mock import patch

from dsa_bench.trace import summarize_trace
from pd_barrier.kvaf_observer import attach_receiver


def test_receive_lifecycle(tmp_path):
    # Two partial publications, a repeated seed, and a replay after decode-ready.
    rows = []
    request = dict(
        id="case-r", seed=SimpleNamespace(generation="g"), paths={}, published=False
    )

    def publish(req):
        if len(req["paths"]) == 2:
            req["published"] = True

    receiver = SimpleNamespace(
        runtime=SimpleNamespace(),
        _pull=lambda: None,
        _finish_cpu_pull=lambda: None,
        release=lambda: None,
        seed=lambda *args: None,
        _maybe_publish=publish,
    )
    for name in (
        "wait_compute",
        "prepare_put",
        "submit_cpu_pull",
        "wait_cpu_pull",
        "commit_put",
    ):
        setattr(receiver.runtime, name, lambda: None)
    config = dict(
        kv_trace=["pd-main-store"], trace_dir="unused", capacity_enabled=False
    )

    def emit(row):
        rows.append(
            dict(
                session_id="s",
                role="D",
                clock="worker",
                rank=1,
                **{k: v for k, v in row.items() if k != "rank"},
            )
        )

    with (
        patch("pd_barrier.kvaf_observer.config", return_value=config),
        patch("pd_barrier.kvaf_observer.Sink", return_value=SimpleNamespace(emit=emit)),
        patch(
            "pd_barrier.kvaf_observer.time.monotonic_ns",
            side_effect=range(0, 10000000, 1000000),
        ),
    ):
        attach_receiver(receiver, 1)
        receiver.seed(request["id"], "external", request["seed"])
        receiver.seed(request["id"], "external", request["seed"])
        receiver._maybe_publish(request)
        request["paths"][0] = {"cpu", "npu"}
        receiver._maybe_publish(request)
        request["paths"][1] = {"cpu"}
        receiver._maybe_publish(request)
        receiver._maybe_publish(request)
    path = tmp_path / "D.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = summarize_trace([path], "case", ["pd-main-store"])
    assert report["kv_receive_total_ms"]["mean"] == 7
    assert report["kv_receive_total_ms"]["count"] == 1
    assert report["receive_requests"][0]["rank"] == 1
    # Old ready-only traces, different clocks, and zero transfers cannot feed the mean.
    ready = rows[-1]
    extra = [
        dict(ready, request_id="case-old"),
        dict(rows[0], clock="other"),
        dict(rows[0], request_id="case-zero"),
        dict(ready, request_id="case-zero", transferred=False),
    ]
    with path.open("a") as out:
        for row in extra:
            print(json.dumps(row), file=out)
    report = summarize_trace([path], "case", ["pd-main-store"])
    assert sorted(r["status"] for r in report["receive_requests"]) == [
        "INCOMPLETE",
        "INCOMPLETE",
        "OK",
        "ZERO_TRANSFER",
    ]
    assert report["kv_receive_total_ms"]["count"] == 1
