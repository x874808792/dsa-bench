"""Optional hook in the internal vLLM DP router. One outstanding decision per case."""

import argparse
import json
import os
import re
from pathlib import Path


def eligible_for(request_id, dp):
    if "dsabudget-" not in request_id:
        return None
    marker = re.search(r"dsabudget-([0-9a-f]{32})-([0-9]+)-warm", request_id)
    if not marker:
        return None
    directory = Path(os.environ["DSA_BENCH_ROUTE_DIR"]) / marker[1]
    ticket = directory / marker[2]
    data = json.loads(ticket.read_text())
    ranks = data["eligible"]
    if (
        data["dp"] != dp
        or not ranks
        or any(type(r) is not int or not 0 <= r < dp for r in ranks)
    ):
        raise ValueError("budget warmup requires the configured full internal DP group")
    return ticket, set(ranks)


def acknowledge(selection, rank):
    if selection is None:
        return
    ticket, ranks = selection
    if rank not in ranks:
        raise ValueError("vLLM selected a rank outside the token budget")
    # Publish a complete result once. Duplicate dispatch must fail closed.
    with ticket.with_suffix(".decision").open("x") as f:
        f.write(str(rank))
    os.link(ticket.with_suffix(".decision"), ticket.with_suffix(".rank"))


# Match the pinned router's selection loop. Keep scoring, tie-breaking, and
# in-flight accounting in the original implementation.
EDITS = (
    (
        "            current_counts = self.lb_engines\n",
        "            from dsa_bench.budget_route import eligible_for, acknowledge\n"
        "            selection = eligible_for(request.request_id, len(self.core_engines))\n"
        "            current_counts = self.lb_engines\n",
    ),
    (
        "                waiting, running, kv_cache_usage = current_counts[idx]\n",
        "                if selection is not None and idx not in selection[1]:\n"
        "                    continue\n                waiting, running, kv_cache_usage = current_counts[idx]\n",
    ),
    (
        "            current_counts[eng_index][0] += self.client_count\n",
        "            acknowledge(selection, eng_index)\n"
        "            current_counts[eng_index][0] += self.client_count\n",
    ),
)


def patch(path, restore=False):
    import ast
    import tempfile

    source = path.read_text()
    present = [source.count(after) for _, after in EDITS]
    if all(n == 1 for n in present):
        if not restore:
            return
        edits = [(after, before) for before, after in EDITS]
    elif any(present) or "from dsa_bench.budget_route import" in source:
        raise ValueError("partially patched internal DP router")
    elif restore:
        if not all(source.count(before) == 1 for before, _ in EDITS):
            raise ValueError("unrecognized internal DP router")
        return
    else:
        edits = EDITS
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("unsupported or partially patched internal DP router")
        source = source.replace(before, after)
    ast.parse(source)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(source)
    os.chmod(f.name, path.stat().st_mode)
    os.replace(f.name, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Install the Native APC token-budget hook"
    )
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    patch(args.vllm_root / "vllm/v1/engine/core_client.py", args.restore)
