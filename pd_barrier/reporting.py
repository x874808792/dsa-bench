"""Pure report formatting, reusable for already completed runs."""

from .metrics import percentile


def client_latency_summary(requests):
    result = {}
    for field in ("client_e2e_ms", "client_ttft_ms"):
        values = [r[field] for r in requests if r.get(field) is not None]
        result[field] = dict(
            count=len(values),
            mean=sum(values) / len(values) if values else None,
            p50=percentile(values, 0.5),
            p90=percentile(values, 0.90),
            p95=percentile(values, 0.95),
            p99=percentile(values, 0.99),
        )
    return result


def number(value):
    return "N/A" if value is None else f"{value:.3f}"


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def render_report(report):
    m = report.get("manifest", {})
    perf = report.get("performance") or {}
    latency = client_latency_summary(report.get("requests", []))
    lines = [
        "",
        "=" * 84,
        f"性能结果 | 每 Rank BS={m.get('batch', '?')} | Input={m.get('input_tokens', '?')} | Output={m.get('output_tokens', '?')}",
        f"正确性: {report.get('status', 'UNKNOWN')} | 性能: {report.get('performance_status', 'UNAVAILABLE')} | BS: {perf.get('batch_status', 'UNAVAILABLE')}",
        "",
        "客户端延迟（ms；逐请求统计）",
        f"{'指标':<8} {'样本数':>8} {'mean':>12} {'p50':>12} {'p90':>12} {'p95':>12} {'p99':>12}",
    ]
    for label, field in [("E2E", "client_e2e_ms"), ("TTFT", "client_ttft_ms")]:
        v = latency[field]
        lines.append(
            f"{label:<10} {v['count']:>8} "
            + " ".join(
                f"{number(v[k]):>12}" for k in ("mean", "p50", "p90", "p95", "p99")
            )
        )
    overall = perf.get("overall_tpot_observation_normalized_ms", {})
    lines += [
        "",
        "总体 TPOT（ms；合并各 Rank 的请求×输出步样本）",
        " | ".join(
            f"{k}: {number(overall.get(k))}"
            for k in ("mean", "p50", "p90", "p95", "p99")
        ),
        f"样本数: {overall.get('count', 0)} | 状态: {overall.get('status', 'UNAVAILABLE')} | 窗口: {overall.get('window_scope') or 'N/A'}",
    ]
    if overall.get("reason"):
        lines.append("总体 TPOT 原因: " + overall["reason"])
    lines += [
        "",
        f"全局 Decode TPS: {number(perf.get('global_decode_tps'))} token/s",
        "Rank    TPS(tok/s)  TPOT均值(ms)    p50(ms)    p90(ms)    p95(ms)    p99(ms)   BS达标率    MTP接受率",
    ]
    for rank, v in sorted(perf.get("per_rank", {}).items(), key=lambda x: int(x[0])):
        t = v.get("tpot_observation_normalized_ms", {})
        lines.append(
            f"{rank:<6} {number(v.get('decode_tps')):>11} {number(t.get('mean')):>13} "
            f"{number(t.get('p50')):>10} {number(t.get('p90')):>10} {number(t.get('p95')):>10} {number(t.get('p99')):>10} "
            f"{percent(v.get('target_batch_step_fraction')):>10} {percent(v.get('mtp', {}).get('acceptance')):>12}"
        )
        lines.append(
            f"  窗口: {v.get('window_scope', 'N/A')} | 实际 BS 分布: {v.get('batch_histogram_steps', {})}"
        )
        if v.get("reason"):
            lines.append("  原因: " + v["reason"])
        if v.get("mtp", {}).get("reason"):
            lines.append("  MTP: " + v["mtp"]["reason"])
    lines += [
        f"MTP 接受率（draft token 加权）: {percent(perf.get('mtp_acceptance'))}",
        "MTP 口径: " + perf.get("mtp_note", "未采集 MTP 验证计数"),
        "KV 传输时间: N/A（总时长未提供；可选 KV trace 分阶段数据需单独汇总）",
        "E2E: 请求发送至流结束；TTFT: 请求发送至首个非空输出，包含准备/屏障等待影响。",
        "TPOT: Scheduler 输出观测间隔 / 新增 token 数；MTP 下分位数不是设备逐 token 发射间隔。",
        "TPS: 测量窗口内 Decode 吞吐；E2E 吞吐与 Decode TPS 不混用。",
    ]
    if perf.get("batch_status") == "TARGET_NOT_MET":
        lines.append("提示: 测量窗口内未持续达到目标 BS；性能数据保留。")
    lines += ["提示: " + w for w in perf.get("warnings", [])]
    lines.append("=" * 84)
    return "\n".join(lines)
