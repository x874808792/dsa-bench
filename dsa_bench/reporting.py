"""Short and verbose are views of identical stored measurements."""

import csv
import json
from .metrics import client_summary


def fmt(v):
    return "N/A" if v is None else f"{v:.3f}"


def pct(v):
    return "N/A" if v is None else f"{v:.2%}"


def render(r, verbose=False):
    c = r.get("config", {})
    perf = r.get("performance", {})
    client = r.get("client", {})
    lines = [
        f"\n场景: {r.get('scenario', r.get('mode', '?'))} | 模型: {r.get('model', '?')} | 数据: {r.get('data_source', '?')}",
        f"Input={r.get('input_tokens', '?')} Output={r.get('output_tokens', '?')} | "
        + (
            f"全局并发={r['concurrency']}"
            if "concurrency" in r
            else f"每 Rank 目标 BS={r.get('batch', '?')}"
        ),
        f"正确性: {r.get('status')} | BS: {r.get('batch_status', perf.get('batch_status', 'UNAVAILABLE'))}",
    ]
    if r.get("plan"):
        header = r["plan"]
        lines[1] = f"Input=原长 Output={header['output_range']} | " + (
            "KVAF 逐池预算"
            if "pool_summary" in r
            else "KVAF HBM 预算"
            if "kvaf_summary" in r
            else f"每 Rank token 预算={header['rank_token_budget']}"
            if "rank_token_budget" in header
            else f"每 Rank 目标 BS={r.get('batch')}"
        )
        lines.append(
            f"dataset_seed={header['dataset_seed']} plan_hash={header['plan_hash']}"
        )
        if pools := r.get("pool_summary"):
            lines.append(
                "Rank 阶段  Target HBM页  Index/MTP块  Target DDR页  请求数（预留/容量）"
            )
            for rank in pools:
                for phase in ("warmup", "decode"):
                    values = "  ".join(
                        f"{rank[phase][k]}/{rank['capacity'][k]}"
                        for k in (
                            "target_hbm",
                            "index_mtp_hbm",
                            "target_ddr",
                            "requests",
                        )
                    )
                    lines.append(f"{rank['rank']:4} {phase:6}  {values}")
        if hbm := r.get("kvaf_summary"):
            total = hbm["total"]
            lines.append(
                f"预计 HBM KV {total['total_hbm_bytes'] / 2**30:.3f}/{total['budget_bytes'] / 2**30:.3f} GiB ({total['utilization']:.2%}) | 卸载 {total['offloaded_requests']}/{total['requests']} | 源 Plan 跳过 {header.get('skipped_no_fit', 'N/A')}"
            )
            if verbose:
                lines.append(
                    "Rank 请求数 卸载数  Main/MiB  Indexer/MiB  MTP/MiB  HBM合计/MiB  预算/MiB  使用率（估算）"
                )
                for v in hbm["ranks"]:
                    parts = " ".join(
                        f"{v[k] / 2**20:10.2f}"
                        for k in (
                            "main_kv_bytes",
                            "indexer_kv_bytes",
                            "mtp_kv_bytes",
                            "total_hbm_bytes",
                            "budget_bytes",
                        )
                    )
                    lines.append(
                        f"{v['rank']:>4} {v['requests']:>6} {v['offloaded_requests']:>6} {parts} {v['utilization']:.2%}"
                    )
                if header.get("scanned_lengths"):
                    lines.append(
                        f"已扫描输入长度分布（条） {header['scanned_lengths']}"
                    )
                lines.append(f"入选输入长度分布（条） {hbm['selected_lengths']}")
        if verbose:
            lines.append(
                "Rank  请求数  输入总量  输入(min/median/max)  目标输出(min/median/max)  实际输出总量  未缓存总量  首token跨度(ms)"
            )
            for row in r["ranks"]:
                lines.append(
                    f"{row['rank']:>4} {row['requests']:>6} {row['input_sum']:>9} {row['input_min']}/{row['input_median']}/{row['input_max']} "
                    f"{row['output_min']}/{row['output_median']}/{row['output_max']} "
                    f"{row['actual_output_sum']} {row['uncached_sum']} {fmt(row['first_token_span_ms'])}"
                )
    if "wave_preemptions" in r:
        lines.append(
            "正式轮服务端抢占计数增量（含同端点其他流量）: "
            + fmt(r["wave_preemptions"])
        )
    if "mean_input_tokens" in client:
        lines.append(
            f"全 Rank 成功请求 n={client['successful']} | 平均输入长度={fmt(client['mean_input_tokens'])} "
            f"平均实际输出长度={fmt(client['mean_output_tokens'])} tokens/请求"
        )
    for name, v in r.get("topology", {}).items():
        lines.append(f"{name}: DP{v['dp']} TP{v['tp']} PP{v.get('pp', 1)}（配置声明）")
    if r.get("error"):
        lines.append("ERROR: " + r["error"])
    lines += [
        "指标（ms）                 count       mean        p50        p90        p95        p99"
    ]
    values = [
        ("E2E / client", client.get("e2e_ms", {})),
        ("TTFT / client", client.get("ttft_ms", {})),
        ("TPOT / client", client.get("tpot_ms", {})),
        ("TPOT / SSE 窗口", client.get("observation_window", {}).get("tpot_ms", {})),
        ("TPOT / Scheduler", perf.get("overall_tpot_observation_normalized_ms", {})),
    ]
    for label, s in values:
        lines.append(
            f"{label:<26} {s.get('count', 0):>5} "
            + " ".join(
                f"{fmt(s.get(k)):>10}" for k in ("mean", "p50", "p90", "p95", "p99")
            )
        )
    lines.append(
        "TPS（客户端输出窗口）: "
        + fmt(client.get("observation_window", {}).get("output_tps"))
        + " token/s；不是 Scheduler Decode TPS"
    )
    window = client.get("observation_window", {})
    if window.get("reason"):
        lines.append("SSE: " + window["reason"])
    mtp = r.get("mtp", {})
    acceptance = perf.get("mtp_acceptance") if perf else mtp.get("acceptance")
    lines += [
        f"TPS（E2E 输出）: {fmt(client.get('output_tps'))} token/s | TPS（Decode 窗口）: {fmt(perf.get('global_decode_tps'))} token/s",
        f"MTP: {pct(acceptance)} | "
        + (
            perf.get("mtp_note", "")
            if perf
            else mtp.get("note", mtp.get("reason", "未采集"))
        ),
        f"请求: 成功 {client.get('successful', 0)} / 失败 {client.get('failed', 0)}",
    ]
    if mtp.get("reason"):
        lines.append("MTP 提示: " + mtp["reason"])
    if r.get("scheduler_reason"):
        lines.append(r["scheduler_reason"])
    if r.get("batch_status") == "TARGET_NOT_MET":
        lines.append("测量窗口内未持续达到目标 Batch；性能结果已保留。")
    if verbose:
        lines.append("配置: " + json.dumps(c, ensure_ascii=False, sort_keys=True))
        lines.append("Rank 指标:")
        for rank, row in perf.get("per_rank", {}).items():
            lines.append(f"  D{rank}: " + json.dumps(row, ensure_ascii=False))
        if not perf:
            ranks = sorted(
                {v["decode_rank"] for v in r.get("requests", []) if "decode_rank" in v}
            )
            for rank in ranks:
                subset = [v for v in r["requests"] if v.get("decode_rank") == rank]
                lines.append(
                    f"  D{rank} 客户端请求分组（非 Scheduler 窗口）: "
                    + json.dumps(
                        client_summary(subset, window=client.get("observation_window")),
                        ensure_ascii=False,
                    )
                )
            if not ranks:
                lines.append("  N/A：没有可验证的请求 Rank 映射")
    trace = r.get("kv_trace")
    if trace:
        lines.append(
            f"KV trace: {trace['status']} | 覆盖 {trace['coverage']} | 丢事件 {trace['dropped_events_reported']}"
        )
        for scope, label in (
            ("operations", "逐操作"),
            ("per_request_sum", "每请求累计"),
        ):
            for name, value in trace.get("metadata", {}).get(scope, {}).items():
                lines.append(
                    f"  KV 元数据 {label} {name}: n={value['count']} "
                    f"mean={fmt(value['mean'])} p50={fmt(value['p50'])} "
                    f"p95={fmt(value['p95'])} p99={fmt(value['p99'])}"
                )
        if v := trace.get("kv_receive_total_ms"):
            lines.append(
                f"  D 每请求 kv_receive_total_ms: n={v['count']} mean={fmt(v['mean'])} "
                f"p50={fmt(v['p50'])} p95={fmt(v['p95'])} p99={fmt(v['p99'])} ms"
            )
        for scenario, group in trace.get("scenarios", {}).items():
            lines.append(f"  {scenario}: {group['status']} | bytes={group['bytes']}")
            for unit, field in (
                ("ms", "spans_ms"),
                ("us", "profile_us"),
                ("GB/s", "bandwidth_GB_s"),
            ):
                for stage, v in group[field].items():
                    lines.append(
                        f"    {stage}: n={v['count']} mean={fmt(v['mean'])} p50={fmt(v['p50'])} p95={fmt(v['p95'])} p99={fmt(v['p99'])} {unit}"
                    )
        grouped = {
            name
            for group in trace.get("scenarios", {}).values()
            for name in group["spans_ms"]
        }
        for name, values in trace["spans_ms"].items():
            if name not in grouped:
                lines.append(
                    f"  共享控制阶段 {name}: n={values['count']} mean={fmt(values['mean'])} p95={fmt(values['p95'])} ms"
                )
        if "mooncake-receive" in trace.get("scenarios", {}):
            g = trace["scenarios"]["mooncake-receive"]
            lines.append(
                f"  逻辑请求={trace['logical_requests']} READ 次数={g['read_call_count']} 请求状态={g['status_counts']}"
            )
        else:
            lines.append(
                f"  K 未关联={trace.get('unlinked_k_samples', 0)} 歧义={trace.get('ambiguous_k_samples', 0)}"
            )
        if verbose:
            lines.append("  Rank trace: " + json.dumps(trace["per_rank"]))
        lines.append(trace["note"])
    for w in r.get("warnings", []) + perf.get("warnings", []):
        lines.append("提示: " + w)
    lines.append(
        "TPOT 来源不同不可直接混比；MTP 批量输出观测不是设备逐 token 发射时间。"
    )
    return "\n".join(lines)


def save_csv(path, r):
    client = r.get("client", {})
    perf = r.get("performance", {})
    window = client.get("observation_window", {})
    mtp = r.get("mtp", {})
    row = {
        "case_id": r.get("case_id"),
        "scenario": r.get("scenario"),
        "status": r.get("status"),
        "batch": r.get("batch"),
        "concurrency": r.get("concurrency"),
        "wave_preemptions": r.get("wave_preemptions"),
        "mean_input_tokens": client.get("mean_input_tokens"),
        "mean_output_tokens": client.get("mean_output_tokens"),
        "input": r.get("input_tokens"),
        "output": r.get("output_tokens"),
        "e2e_mean_ms": client.get("e2e_ms", {}).get("mean"),
        "ttft_mean_ms": client.get("ttft_ms", {}).get("mean"),
        "client_tpot_mean_ms": client.get("tpot_ms", {}).get("mean"),
        "client_tpot_p90_ms": client.get("tpot_ms", {}).get("p90"),
        "sse_tpot_mean_ms": window.get("tpot_ms", {}).get("mean"),
        "sse_tpot_p90_ms": window.get("tpot_ms", {}).get("p90"),
        "sse_output_tps": window.get("output_tps"),
        "scheduler_tpot_p90_ms": perf.get(
            "overall_tpot_observation_normalized_ms", {}
        ).get("p90"),
        "scheduler_tpot_mean_ms": perf.get(
            "overall_tpot_observation_normalized_ms", {}
        ).get("mean"),
        "e2e_output_tps": client.get("output_tps"),
        "decode_window_tps": perf.get("global_decode_tps"),
        "mtp_acceptance": perf.get("mtp_acceptance") if perf else mtp.get("acceptance"),
    }
    if hbm := r.get("kvaf_summary"):
        row.update({"kvaf_estimated_" + k: v for k, v in hbm["total"].items()})
    for scope in ("operations", "per_request_sum"):
        for metric, values in (
            r.get("kv_trace", {}).get("metadata", {}).get(scope, {}).items()
        ):
            for stat, value in values.items():
                row[f"trace.metadata.{scope}.{metric}.{stat}"] = value
    for stat, value in r.get("kv_trace", {}).get("kv_receive_total_ms", {}).items():
        row[f"trace.kv_receive_total_ms.{stat}"] = value
    for scenario, group in r.get("kv_trace", {}).get("scenarios", {}).items():
        prefix = f"trace.{scenario}"
        row[f"{prefix}.status"] = group["status"]
        if scenario == "mooncake-receive":
            for key in (
                "read_call_count",
                "metadata_cache_hits",
                "metadata_cache_misses",
                "cached_metadata_requests",
                "cold_metadata_requests",
            ):
                row[f"{prefix}.{key}"] = group[key]
        for source, size in group["bytes"].items():
            row[f"{prefix}.bytes.{source}"] = size
        for field in ("spans_ms", "profile_us", "bandwidth_GB_s"):
            for metric, values in group[field].items():
                for statistic, value in values.items():
                    row[f"{prefix}.{field}.{metric}.{statistic}"] = value
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
