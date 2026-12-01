import pytest

from dsa_bench.metadata_report import summarize
from pd_barrier import metadata_trace as probe


def test_request_and_deployment_scopes():
    def event(op, job=None, request=None):
        return dict(event="P_METADATA_RPC", session_id="s", start_ns=20,
                    end_ns=1000020, op=op, job=job, request_id=request)

    rows = [event("hello"), event("plan", "j", "case-r1"),
            event("pull_pair", "j"), event("pull_pair", "j"),
            event("plan", "other", "previous-r2"), event("pull_pair", "other"),
            event("pull_pair", "unmapped")]
    summary = summarize(rows, "case", ["pd-main-store"])
    key = "P_METADATA_RPC.pull_pair.ms"
    assert summary["operations"][key]["count"] == 2
    assert summary["per_request_sum"][key]["mean"] == 2
    assert "deployment.P_METADATA_RPC.hello.ms" in summary["operations"]
    assert "deployment.P_METADATA_RPC.hello.ms" not in summary["per_request_sum"]
    assert not summarize(rows, "case", [])


def test_rpc_preserves_result_exception_and_wire_sizes(monkeypatch):
    events = []

    class Sink:
        emit = staticmethod(events.append)

    monkeypatch.setitem(probe.sinks, "P", Sink())

    def send():
        probe.size("request_bytes", 17)
        probe.size("response_bytes", 9)
        return True

    msg = dict(op="pull", paired_cpu={}, job="j")
    assert probe.observe_rpc("P_METADATA_RPC", "P", msg, send) is True
    assert events[0]["op"] == "pull_pair"
    assert events[0]["request_bytes"] == 17
    assert events[0]["response_bytes"] == 9
    with pytest.raises(TimeoutError):
        probe.observe_rpc("P_METADATA_RPC", "P", msg, lambda: (_ for _ in ()).throw(TimeoutError()))
    assert events[1]["status"] == "error"
    assert probe.wire.get() is None
