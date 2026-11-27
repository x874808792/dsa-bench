"""Scenario selection shared by configuration and worker hooks."""

TRACE_SCENARIOS = ("pd-main-store", "pd-npu-receive", "decode-main-read")


MOONCAKE = "mooncake-receive"


def trace_scenarios(value):
    if value is False or value == "off":
        return ()
    values = value.split(",") if isinstance(value, str) else value
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("trace.mode requires off or a nonempty scenario list")
    if list(values) == [MOONCAKE]:
        return (MOONCAKE,)
    if any(not isinstance(v, str) or v not in TRACE_SCENARIOS for v in values):
        raise ValueError(
            "trace.mode requires pd-main-store, pd-npu-receive, decode-main-read; off must stand alone; host/sdk were removed"
        )
    if len(set(values)) != len(values):
        raise ValueError("duplicate trace scenario")
    return tuple(v for v in TRACE_SCENARIOS if v in values)
