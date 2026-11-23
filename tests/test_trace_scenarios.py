import itertools
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import yaml

from dsa_bench.config import load, template
from dsa_bench.trace import summarize_trace
from dsa_bench.trace_modes import TRACE_SCENARIOS, trace_scenarios
from pd_barrier.kvaf_observer import attach_receiver, _local
from pd_barrier.decode_trace import DecodeTrace


@pytest.mark.parametrize(
    "selection",
    [list(s) for n in (1, 2, 3) for s in itertools.combinations(TRACE_SCENARIOS, n)],
)
def test_config_combinations(tmp_path, selection):
    raw = template("kvaf-lb")
    raw["trace"] = {"mode": selection}
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load(path)["trace"]["mode"] == selection


@pytest.mark.parametrize(
    "value",
    ["host", "sdk", ["off", "pd-main-store"], [], ["pd-main-store"] * 2, True, 7],
)
def test_invalid_modes(value):
    with pytest.raises(ValueError):
        trace_scenarios(value)


def test_yaml_off_and_env_file(tmp_path):
    from dsa_bench.runtime import prepare

    raw = template("kvaf-lb")
    raw["trace"] = {"mode": False}
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(raw))
    c = load(path)
    assert c["trace"]["mode"] == "off"
    prepare(c)
    assert "KVAF_CPU_PULL_PROFILE=0" in (tmp_path / ".bench/k-trace.env").read_text()
    c["trace"]["mode"] = ["pd-main-store"]
    prepare(c)
    assert "KVAF_CPU_PULL_PROFILE=1" in (tmp_path / ".bench/k-trace.env").read_text()


class Sink:
    def __init__(self, *args):
        self.rows = []
        self.dropped = 0

    def emit(self, row):
        self.rows.append(row)

    def flush(self):
        pass


def receiver(pull):
    runtime = NS(lock=threading.RLock())
    for name in (
        "prepare_put",
        "submit_cpu_pull",
        "wait_cpu_pull",
        "commit_put",
        "wait_compute",
    ):
        setattr(runtime, name, lambda *a, **kw: None)
    runtime.batch_get_raw_addr = lambda *a, **kw: {
        "state": "done",
        "sequence": 1,
        "profile": {"kernel_event_us": 3},
    }
    return NS(
        runtime=runtime,
        _pull=pull,
        _finish_cpu_pull=lambda *a, **kw: None,
        requests={},
        release=lambda *a, **kw: None,
    )


def job_message():
    ready = NS(sequence=8, mr_id=3, source=NS(source_id=5, region_id=2, region_epoch=4))
    job = NS(
        request_id="case-A-0",
        generation="gen",
        layer="layer.0",
        first=0,
        tokens=128,
        final=True,
        member=0,
        transfers=[],
    )
    return job, dict(path="cpu", batch=0, ready=ready)


def test_split_cpu_pull_and_replay():
    sink = Sink()
    job, msg = job_message()
    transfer = NS(ready=msg["ready"], segments=NS(lengths=[128, 128]))

    def pull(job, message, *, submit_only=False, transfer=None):
        if submit_only:
            job.transfers.append(globals_transfer)
            return globals_transfer
        return True

    globals_transfer = transfer
    r = receiver(pull)
    cfg = dict(kv_trace=["pd-main-store"], trace_dir="unused", capacity_enabled=False)
    with (
        patch("pd_barrier.kvaf_observer.config", return_value=cfg),
        patch("pd_barrier.kvaf_observer.Sink", return_value=sink),
    ):
        attach_receiver(r, 0)
    marker = {"outer": True}
    _local.context = marker
    assert r._pull(job, msg, submit_only=True) is transfer
    assert not any(x["event"] == "CPU_PULL_TOTAL" for x in sink.rows)
    assert r._pull(job, msg, transfer=transfer) is True
    assert _local.context is marker
    assert r._pull(job, msg) is True
    totals = [x for x in sink.rows if x["event"] == "CPU_PULL_TOTAL"]
    assert len(totals) == 1
    assert totals[0]["source_id"] == 5
    assert [x["bytes"] for x in sink.rows if x["event"] == "PULL_BYTES"] == [256]
    _local.context = {}


def test_off_no_trace_wrappers():
    r = receiver(lambda *a, **kw: True)
    originals = (r._pull, r.runtime.batch_get_raw_addr)
    with (
        patch(
            "pd_barrier.kvaf_observer.config",
            return_value=dict(kv_trace="off", capacity_enabled=False),
        ),
        patch("pd_barrier.kvaf_observer.Sink") as factory,
    ):
        attach_receiver(r, 0)
        factory.assert_not_called()
    assert originals == (r._pull, r.runtime.batch_get_raw_addr)


def test_failure_and_unselected_path():
    sink = Sink()
    job, msg = job_message()
    r = receiver(lambda *a, **kw: {"error": "failed"})
    with (
        patch(
            "pd_barrier.kvaf_observer.config",
            return_value=dict(
                kv_trace="pd-main-store", trace_dir="unused", capacity_enabled=False
            ),
        ),
        patch("pd_barrier.kvaf_observer.Sink", return_value=sink),
    ):
        attach_receiver(r, 0)
    assert r._pull(job, msg) == {"error": "failed"}
    assert sink.rows[-1]["status"] == "error"
    assert not any(x["event"] == "PULL_BYTES" for x in sink.rows)
    before = len(sink.rows)
    assert r._pull(job, dict(msg, path="npu")) == {"error": "failed"}
    assert len(sink.rows) == before


def sample_rows():
    context = dict(
        role="D",
        rank=0,
        request_id="case-A-0",
        generation="g",
        layer="l",
        first=0,
        tokens=128,
        member=0,
        path="cpu",
        batch=0,
        sequence=8,
        mr_id=3,
        source_id=5,
        region_id=2,
        region_epoch=4,
    )
    return [
        dict(context, event="PULL_BYTES", bytes=256),
        dict(context, event="CPU_PULL_TOTAL", start_ns=0, end_ns=1000000),
    ]


def k_line(**updates):
    data = dict(
        status=0,
        bytes=256,
        build_us=2,
        post_us=3,
        cq_wait_us=5,
        total_us=11,
        profile_id=1,
        batch=99,
        mr=3,
        region_id=2,
        region_epoch=4,
        source_id=5,
        sequence=8,
    )
    data.update(updates)
    return "[KVAF_CPU] CPU_PULL_PROFILE mode=batch " + " ".join(
        f"{k}={v}" for k, v in data.items()
    )


def test_k_join_not_batch_number_and_no_double_count(tmp_path):
    (tmp_path / "D.jsonl").write_text("\n".join(map(json.dumps, sample_rows())))
    (tmp_path / "K.log").write_text(k_line() + "\n" + k_line())
    report = summarize_trace([tmp_path], "case-A", ["pd-main-store"])
    sc = report["scenarios"]["pd-main-store"]
    assert sc["status"] == "COLLECTED"
    assert sc["bytes"] == {"D": 256, "K": 256}
    assert report["bytes"] == {"cpu": 256}
    assert sc["profile_us"]["K_CPU_PULL.transfer_us"]["mean"] == 8
    assert sc["bandwidth_GB_s"]["K_CPU_PULL.transfer_us"]["mean"] == pytest.approx(
        0.032
    )


def test_k_identity_and_bad_samples(tmp_path):
    (tmp_path / "D.jsonl").write_text("\n".join(map(json.dumps, sample_rows())))
    (tmp_path / "K.log").write_text(
        k_line(region_epoch=99) + "\n" + k_line(total_us="nan")
    )
    report = summarize_trace([tmp_path], "case-A", ["pd-main-store"])
    assert report["status"] == "PARTIAL"
    assert report["unlinked_k_samples"] == 1
    assert report["invalid_lines_or_intervals"] == 1
    assert "K" not in report["scenarios"]["pd-main-store"]["bytes"]


def test_failed_profile_excluded_and_missing_scenario(tmp_path):
    (tmp_path / "D.jsonl").write_text(
        json.dumps(
            dict(
                event="NPU_PULL",
                role="D",
                status="error",
                request_id="case-A-0",
                profile={"kernel_event_us": 123},
                start_ns=0,
                end_ns=2000,
            )
        )
    )
    r = summarize_trace([tmp_path], "case-A", list(TRACE_SCENARIOS))
    assert r["sdk_profile_us"] == {}
    assert r["scenarios"]["decode-main-read"]["status"] == "UNAVAILABLE"
    assert r["scenarios"]["pd-npu-receive"]["status"] == "PARTIAL"


class Tensor:
    shape = (1, 656)

    def __init__(self, value=2):
        self.value = value

    def numel(self):
        return 656

    def element_size(self):
        return 1

    def copy_(self, other, **kw):
        self.value = other.value

    def item(self):
        return self.value


class Event:
    ready = False

    def __init__(self, **kw):
        pass

    def record(self, stream):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True

    def elapsed_time(self, end):
        return 0.5


def test_decode_completion_and_miss_snapshot():
    sink = Sink()
    torch = NS(
        npu=NS(
            Event=Event,
            current_stream=lambda device: object(),
            stream=lambda stream: nullcontext(),
        ),
        empty_like=lambda tensor, **kw: Tensor(0),
    )
    trace = DecodeTrace(sink, torch, "npu")
    args = tuple(Tensor() for _ in range(7))
    result = object()
    assert (
        trace.read(
            lambda *a, **kw: result, args, {}, dict(request_ids=["case-A"], layer="l")
        )
        is result
    )
    assert [x["event"] for x in sink.rows] == ["DECODE_MAIN_READ_SUBMIT"]
    args[4].value = 99
    trace.drain()
    assert len(trace.pending) == 1
    trace.drain(wait=True)
    assert not trace.pending
    assert sink.rows[-1]["bytes"] == 2 * 656
    assert sink.rows[-1]["profile"]["kernel_event_us"] == 500


def test_decode_graph_rejected_before_submit():
    torch = NS(
        npu=NS(
            current_stream=lambda device: object(),
            is_current_stream_capturing=lambda: True,
        )
    )
    trace = DecodeTrace(Sink(), torch, "npu")
    with pytest.raises(RuntimeError, match="enforce-eager"):
        trace.read(lambda *a, **kw: pytest.fail("must not submit"), (None,) * 7, {}, {})


def test_k_conflicting_duplicate_rejected(tmp_path):
    (tmp_path / "D.jsonl").write_text("\n".join(map(json.dumps, sample_rows())))
    (tmp_path / "K.log").write_text(k_line() + "\n" + k_line(total_us=100))
    r = summarize_trace([tmp_path], "case-A", ["pd-main-store"])
    assert r["ambiguous_k_samples"] == 2
    assert "K" not in r["scenarios"]["pd-main-store"]["bytes"]


def test_k_bytes_mismatch_rejected(tmp_path):
    (tmp_path / "D.jsonl").write_text("\n".join(map(json.dumps, sample_rows())))
    (tmp_path / "K.log").write_text(k_line(bytes=512))
    r = summarize_trace([tmp_path], "case-A", ["pd-main-store"])
    assert r["unlinked_k_samples"] == 1
    assert r["scenarios"]["pd-main-store"]["status"] == "PARTIAL"


def test_startup_requires_eager(monkeypatch):
    from dsa_bench.runtime import configure

    monkeypatch.setenv("DSA_BENCH_CONFIG", "/unused")
    with patch(
        "dsa_bench.runtime.service_config",
        return_value=({"scenario": "kvaf-lb"}, {"kv_trace": ["decode-main-read"]}),
    ):
        with pytest.raises(ValueError, match="enforce-eager"):
            configure(NS(model_config=NS(enforce_eager=False)))
        configure(NS(model_config=NS(enforce_eager=True)))


def test_scenario_filter_isolation(tmp_path):
    rows = sample_rows()
    rows.append(
        dict(
            event="DECODE_MAIN_READ",
            role="D",
            request_ids=["case-A-0"],
            read_id=1,
            layer="l",
            bytes=656,
            profile={"kernel_event_us": 2},
        )
    )
    (tmp_path / "D.jsonl").write_text("\n".join(map(json.dumps, rows)))
    r = summarize_trace([tmp_path], "case-A", ["decode-main-read"])
    assert set(r["scenarios"]) == {"decode-main-read"}
    assert r["bytes"] == {"decode": 656}
    assert r["status"] == "COLLECTED"
    assert summarize_trace([tmp_path], "case-A", "off")["matched_events"] == 0
