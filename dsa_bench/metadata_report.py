"""Aggregate metadata events without charging shared startup to requests."""
from collections import defaultdict
from .metrics import stats

PREPARATION = {"D_PULL_PLAN", "D_CPU_PULL_PREPARE", "D_NPU_PULL_PREPARE"}
RPC = {"P_METADATA_RPC", "D_METADATA_HANDLER"}


def summarize(rows, case_id, selected):
    if not {"pd-main-store", "pd-npu-receive"}.intersection(selected):
        return {}
    events = [r for r in rows if r["event"] in PREPARATION | RPC]
    jobs = defaultdict(set)
    sessions = set()
    for r in events:
        req = r.get("request_id")
        if req and (not case_id or case_id in req):
            sessions.add(r.get("session_id"))
        if req and r.get("job") and r.get("op") == "plan":
            jobs[r.get("session_id"), r["job"]].add(req)

    samples = defaultdict(list)
    totals = defaultdict(lambda: defaultdict(float))
    errors = defaultdict(int)
    for r in events:
        stage = r["event"]
        if stage == "D_CPU_PULL_PREPARE" and "pd-main-store" not in selected:
            continue
        if stage == "D_NPU_PULL_PREPARE" and "pd-npu-receive" not in selected:
            continue
        session = r.get("session_id")
        req = r.get("request_id")
        op = r.get("op")
        startup = op in ("hello", "register")
        if startup:
            if session not in sessions:
                continue
        else:
            if not req:
                candidates = jobs.get((session, r.get("job")), ())
                if len(candidates) != 1:
                    continue
                req = next(iter(candidates))
            if case_id and case_id not in req:
                continue
        prefix = ("deployment." if startup else "") + stage
        if op:
            prefix += "." + op
        if r.get("status", "ok") != "ok":
            errors[prefix] += 1
            continue
        begin, end = r.get("start_ns"), r.get("end_ns")
        if type(begin) != int or type(end) != int or end < begin:
            continue
        key = prefix + ".ms"
        elapsed = (end - begin) / 1e6
        samples[key].append(elapsed)
        if not startup:
            totals[key][session, req] += elapsed
        for field in ("request_bytes", "response_bytes"):
            value = r.get(field)
            if type(value) is int and value >= 0:
                samples[prefix + "." + field].append(value)
    return {
        "operations": {k: stats(v) for k, v in samples.items()},
        "per_request_sum": {k: stats(list(v.values())) for k, v in totals.items()},
        "failed_calls": dict(errors),
    }
