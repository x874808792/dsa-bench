import asyncio
import pytest
import yaml
from dsa_bench import budget, budget_cost as bc, plan
from dsa_bench.config import load
from test_varlen import setup_case


def cfg(**kw):
    return dict(
        {"available_kv_gib": 10, "kvaf_resident_kv": 32768, "kvaf_hot_kv": 4096}, **kw
    )


def sample(n, i=0):
    return dict(sample_id=str(i), prompt_token_ids=[1] * n, output_tokens=3)


def test_cost():
    p = bc.normalize(cfg(lookahead_tokens=2), 2)
    a = bc.estimate(sample(32768), p)
    b = bc.estimate(sample(32769), p)
    assert not a["offloaded"] and b["offloaded"]
    assert a["total_hbm_bytes"] == 32896 * 54728
    assert b["total_hbm_bytes"] == 32896 * 3560 + 4224 * 51168
    assert bc.estimate(sample(124), p)["aligned_tokens"] == 256
    assert bc.capacities(p) == [9 * 2**30] * 2
    assert (
        load("examples/kvaf-varlen.yaml")["test"]["kvaf_budget"]["utilization"] == 0.8
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(available_kv_gib=[1]),
        dict(utilization=1.1),
        dict(block_size=0),
        dict(fake=2),
        dict(lookahead_tokens=-1),
        dict(fill_policy="sort"),
    ],
)
def test_validate(bad):
    with pytest.raises(ValueError):
        bc.normalize(cfg(**bad), 2)


def test_exclusive(tmp_path):
    f = setup_case(tmp_path)
    raw = yaml.safe_load(f.read_text())
    raw["test"]["kvaf_budget"] = cfg()
    f.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="exactly one"):
        load(f)


@pytest.mark.parametrize("policy,count", [("skip_no_fit", 2), ("first_no_fit", 1)])
def test_skip_and_replay(tmp_path, monkeypatch, policy, count):
    c = load(setup_case(tmp_path))
    c["topology"]["mixed"]["dp"] = 1
    c["test"].pop("rank_token_budget")
    unit = 54728 * 128
    c["test"]["kvaf_budget"] = bc.normalize(
        cfg(available_kv_gib=2 * unit / 2**30, utilization=1, fill_policy=policy), 1
    )

    def candidates(c, hist):
        for i, n in enumerate((10, 200, 10)):
            bc.observe(hist, n)
            yield sample(n, i)

    async def fake(*a, **kw):
        return {"status": "PASSED"}

    monkeypatch.setattr(budget, "request", fake)
    monkeypatch.setattr(plan, "candidates", candidates)
    h, rows = asyncio.run(budget.discover(c, "case", {}, lambda msg: None))
    assert h["version"] == 3 and len(rows) == count
    assert h["kvaf_summary"]["total"]["total_hbm_bytes"] == count * unit
    assert h["skipped_no_fit"] == count - 1
    f = tmp_path / "v3"
    plan.write(f, h, rows)
    assert plan.replay(c, f) == (h, rows)
    c["test"]["kvaf_budget"] = {**c["test"]["kvaf_budget"], "utilization": 0.1}
    with pytest.raises(ValueError, match="exceeds KVAF"):
        plan.replay(c, f)


def test_v2_replay_under_new_budget(tmp_path):
    c = load(setup_case(tmp_path))
    r = dict(sample(10), target_rank=1, rank_order=0)
    h = dict(
        **plan.signature(c),
        requests_by_rank=[0, 1],
        reserved_tokens_by_rank=[0, 13],
        dataset_seed=42,
    )
    f = tmp_path / "v2"
    plan.write(f, dict(**h, plan_hash=plan.plan_hash(h, [r])), [r])
    c["test"].pop("rank_token_budget")
    c["test"]["kvaf_budget"] = bc.normalize(cfg(), 2)
    assert plan.replay(c, f)[1] == [r]
    c["test"]["kvaf_budget"] = bc.normalize(cfg(available_kv_gib=[10, 0.001]), 2)
    with pytest.raises(ValueError, match="rank 1 exceeds"):
        plan.replay(c, f)
