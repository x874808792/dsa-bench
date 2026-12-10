import asyncio
import json

import pytest
import yaml

from dsa_bench import budget, kvaf_pools as pools, plan
from dsa_bench.config import load
from test_varlen import setup_case


def logs(tmp, dp=2):
    text = ""
    for i in range(dp):
        for line in (
            f"KVAF cache layout | DP rank={i} | TP rank=0",
            "APC storage: Target DDR=3355392 tokens | Index/MTP HBM=1852800 tokens",
            f"Decode admission: max_num_seqs={i + 1} | Target HBM=370560 token slots | offload=16896 token slots/request",
            "Full-length decode: max_model_len=524288 | max concurrent=3",
        ):
            text += f"(Worker_DP{i} pid={100 + i}) INFO {line}\n"
    path = tmp / "output"
    path.write_text(text)
    return path


def test_import(tmp_path):
    p = logs(tmp_path)
    layout = pools.import_logs([p], 2, 65536, 3)
    assert layout["ranks"][0] == dict(
        rank=0,
        requests=1,
        target_hbm=2895,
        index_mtp_hbm=14475,
        target_ddr=26214,
        offload_pages=132,
        max_model_len=524288,
    )
    with pytest.raises(ValueError, match="duplicate"):
        pools.import_logs([p, p], 2, 65536, 3)
    with pytest.raises(ValueError, match="2 global"):
        pools.import_logs([logs(tmp_path, 1)], 2, 65536, 3)


@pytest.mark.parametrize("resource", pools.FIELDS)
def test_independent_limits(tmp_path, resource):
    layout = pools.import_logs([logs(tmp_path)], 2, 65536, 3)
    cap = layout["ranks"][0]
    cap.update(dict.fromkeys(pools.FIELDS, 10000))
    ledger = pools.Ledger(dict(layout=layout))
    row = dict(prompt_token_ids=[1] * 65000, output_tokens=1024)
    warm = ledger.demand(row, 0, True)
    decode = ledger.demand(row, 0, False)
    assert warm["target_hbm"] == 508 and decode == dict(
        target_hbm=132, index_mtp_hbm=516, target_ddr=518, requests=1
    )
    cap[resource] = 2 * max(warm[resource], decode[resource]) - 1
    assert ledger.check(row, 0, reserve=True) is None
    before = json.dumps(ledger.used)
    assert resource in ledger.check(row, 0, reserve=True)
    assert json.dumps(ledger.used) == before


def test_pool_routing_and_replay(tmp_path, monkeypatch):
    cfg = setup_case(tmp_path)
    raw = yaml.safe_load(cfg.read_text())
    layout = pools.import_logs([logs(tmp_path)], 2, 65536, 3)
    (tmp_path / "layout.json").write_text(json.dumps(layout))
    del raw["test"]["rank_token_budget"]
    raw["test"]["kvaf_budget"] = dict(pool_file="layout.json")
    cfg.write_text(yaml.safe_dump(raw))
    c = load(cfg)
    offers = []

    async def ack(*args, headers, route_ack, **kw):
        allowed = json.loads(headers["X-DSA-Allowed-Ranks"])["eligible"]
        offers.append(allowed)
        route_ack.set_result(allowed[0])
        return {"status": "PASSED"}

    monkeypatch.setattr(budget, "request", ack)
    header, rows = asyncio.run(budget.discover(c, "pool", {}, lambda msg: None))
    assert offers == [[0, 1], [1], [1]]
    assert header["requests_by_rank"] == [1, 2] and header["version"] == 4
    path = tmp_path / "p"
    plan.write(path, header, rows)
    assert plan.replay(c, path) == (header, rows)
    assert (
        pools.summarize(c["test"]["kvaf_budget"], rows, True)[1]["warmup"]["requests"]
        == 1
    )
    c["test"]["kvaf_budget"]["layout"]["ranks"][1]["requests"] = 1
    with pytest.raises(ValueError, match="rank 1 .* exceeds requests"):
        plan.replay(c, path)


@pytest.mark.parametrize("version", [2, 3])
def test_old_plan_on_pool_target(tmp_path, version):
    from dsa_bench import budget_cost as bc
    from test_kvaf_budget import cfg as byte_budget

    c = load(setup_case(tmp_path))
    row = dict(
        sample_id="row-1",
        prompt_token_ids=[1] * 10,
        output_tokens=3,
        target_rank=0,
        rank_order=0,
    )
    if version == 3:
        c["test"].pop("rank_token_budget")
        old = bc.normalize(byte_budget(), 2)
        c["test"]["kvaf_budget"] = old
        row["kvaf"] = bc.estimate(row, old)
    h = dict(
        **plan.signature(c),
        dataset_seed=1,
        requests_by_rank=[1, 0],
        reserved_tokens_by_rank=[13, 0],
    )
    if version == 3:
        h["kvaf_summary"] = bc.summarize(old, [row])
    p = tmp_path / "old"
    plan.write(p, dict(**h, plan_hash=plan.plan_hash(h, [row])), [row])
    c["test"].pop("rank_token_budget", None)
    cap = pools.import_logs([logs(tmp_path)], 2, 65536, 3)
    c["test"]["kvaf_budget"] = dict(layout=cap, fill_policy="skip_no_fit")
    assert plan.replay(c, p)[1] == [row]
    cap["ranks"][0]["target_ddr"] = 2
    with pytest.raises(ValueError, match="exceeds target_ddr"):
        plan.replay(c, p)


def test_shared_replacement_pool_plan(tmp_path):
    c = load(setup_case(tmp_path))
    c["test"].pop("rank_token_budget")
    layout = pools.import_logs([logs(tmp_path)], 2, 65536, 3)
    cfg = c["test"]["kvaf_budget"] = dict(layout=layout, fill_policy="skip_no_fit")
    rows = [
        dict(
            sample_id=str(i),
            prompt_token_ids=[i] * n,
            output_tokens=3,
            dataset_row=i + 1,
            target_rank=1,
            rank_order=i,
        )
        for i, n in enumerate([8, 10])
    ]
    h = dict(
        **plan.signature(c),
        requests_by_rank=[0, 2],
        reserved_tokens_by_rank=[0, 24],
        pool_summary=pools.summarize(cfg, rows),
    )
    h["plan_hash"] = plan.plan_hash(h, rows)
    b = tmp_path / "B"
    b.write_text("\n".join(json.dumps(dict(question=list(range(n)))) for n in [8, 10]))
    derived, rows = plan.substitute_dataset(c, h, rows, b)
    path = tmp_path / "Bplan"
    plan.write(path, derived, rows)
    assert plan.replay(c, path) == (derived, rows)
    assert derived["pool_summary"][1]["warmup"]["requests"] == 1
