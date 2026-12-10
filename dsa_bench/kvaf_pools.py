"""GLM TP1/PP1 KVAF pool capacities in logical 128-token pages."""

import argparse
import json
import re
from pathlib import Path

PAGE = 128
FIELDS = ("target_hbm", "index_mtp_hbm", "target_ddr", "requests")
PHASES = ("warmup", "decode")


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def validate(layout, dp):
    if layout.get("version") != 1 or layout.get("block_size") != PAGE:
        raise ValueError("expected KVAF layout version 1 with 128-token blocks")
    for key in ("resident_threshold", "lookahead_tokens", "max_model_len"):
        integer(layout.get(key), key, 0 if key == "lookahead_tokens" else 1)
    ranks = layout.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != dp:
        raise ValueError(f"layout must contain {dp} global DP ranks")
    for i, rank in enumerate(ranks):
        if rank.get("rank") != i:
            raise ValueError(f"missing or out-of-order global rank {i}")
        for key in (*FIELDS, "offload_pages"):
            integer(rank.get(key), key)
    return layout


def pages(tokens):
    return (tokens + PAGE - 1) // PAGE


def import_logs(paths, dp, threshold, lookahead):
    ranks = {}
    lengths = set()
    for path in paths:
        workers = {}
        with Path(path).open(errors="replace") as stream:
            for line in stream:
                pid = re.search(r"pid=(\d+)\)", line)
                if not pid:
                    continue
                pid = pid[1]
                header = re.search(
                    r"KVAF cache layout \| DP rank=(\d+) \| TP rank=(\d+)", line
                )
                if header:
                    rank, tp = map(int, header.groups())
                    if tp or rank in ranks:
                        raise ValueError(
                            f"duplicate rank {rank} or unsupported TP rank {tp}; use one launch"
                        )
                    workers[pid] = ranks[rank] = {"rank": rank}
                item = workers.get(pid)
                if item is None:
                    continue
                apc = re.search(
                    r"APC storage: Target DDR=(\d+) tokens \| Index/MTP HBM=(\d+) tokens",
                    line,
                )
                decode = re.search(
                    r"Decode admission: max_num_seqs=(\d+) \| Target HBM=(\d+) token slots \| offload=(\d+) token slots/request",
                    line,
                )
                full = re.search(r"Full-length decode: max_model_len=(\d+)", line)
                slots = {}
                if apc:
                    slots.update(target_ddr=int(apc[1]), index_mtp_hbm=int(apc[2]))
                if decode:
                    item["requests"] = int(decode[1])
                    slots.update(
                        target_hbm=int(decode[2]), offload_pages=int(decode[3])
                    )
                for key, n in slots.items():
                    if n % PAGE:
                        raise ValueError(f"rank {item['rank']} unaligned {key}: {n}")
                    item[key] = n // PAGE
                if full:
                    lengths.add(int(full[1]))
                    item["max_model_len"] = int(full[1])
    if len(lengths) != 1 or any("max_model_len" not in r for r in ranks.values()):
        raise ValueError("missing or inconsistent Full-length decode lines")
    layout = dict(
        version=1,
        block_size=PAGE,
        resident_threshold=threshold,
        lookahead_tokens=lookahead,
        max_model_len=lengths.pop(),
        ranks=[ranks[i] for i in sorted(ranks)],
    )
    return validate(layout, dp)


def main():
    parser = argparse.ArgumentParser(
        description="Import KVAF mixed TP1 startup logs from one service launch"
    )
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--dp", type=int, required=True)
    parser.add_argument("--resident-threshold", type=int, required=True)
    parser.add_argument("--lookahead-tokens", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    try:
        layout = import_logs(a.logs, a.dp, a.resident_threshold, a.lookahead_tokens)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as f:
            json.dump(layout, f, indent=2)
            f.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{a.out}: {a.dp} ranks")


class Ledger:
    def __init__(self, cfg):
        self.layout = cfg["layout"]
        self.used = [
            {phase: dict.fromkeys(FIELDS, 0) for phase in PHASES}
            for _ in self.layout["ranks"]
        ]

    def demand(self, row, rank, warm):
        cap = self.layout["ranks"][rank]
        length = len(row["prompt_token_ids"]) + (1 if warm else row["output_tokens"])
        if length > self.layout["max_model_len"]:
            raise ValueError(f"request exceeds service max_model_len: {length}")
        history = pages(length + self.layout["lookahead_tokens"])
        return dict(
            target_hbm=history
            if length <= self.layout["resident_threshold"]
            else cap["offload_pages"],
            index_mtp_hbm=history,
            target_ddr=history + 2,
            requests=1,
        )

    def check(self, row, rank, *, warm=True, reserve=False):
        cap = self.layout["ranks"][rank]
        charges = {}
        for phase in PHASES:
            if phase == "warmup" and not warm:
                continue
            demand = self.demand(row, rank, phase == "warmup")
            used = self.used[rank][phase]
            for key, n in demand.items():
                total = used[key] + n
                if total > cap[key]:
                    return f"rank {rank} {phase} exceeds {key}: {total} > {cap[key]}"
            charges[phase] = demand
        if reserve:
            for phase, demand in charges.items():
                for key, n in demand.items():
                    self.used[rank][phase][key] += n
        return None

    def summary(self):
        return [
            dict(rank=i, capacity={k: cap[k] for k in FIELDS}, **self.used[i])
            for i, cap in enumerate(self.layout["ranks"])
        ]


def summarize(cfg, rows, longest=False):
    selected = {}
    if longest:
        for i, row in enumerate(rows):
            rank = row["target_rank"]
            if rank not in selected or len(row["prompt_token_ids"]) > len(
                rows[selected[rank]]["prompt_token_ids"]
            ):
                selected[rank] = i
    ledger = Ledger(cfg)
    for i, row in enumerate(rows):
        rank = row["target_rank"]
        error = ledger.check(
            row, rank, warm=not longest or selected[rank] == i, reserve=True
        )
        if error:
            raise ValueError(error)
    return ledger.summary()


if __name__ == "__main__":
    main()
