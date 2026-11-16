# Phase2 0.2.1 性能表与 MTP 计数更新

每组测试结束后自动打印：

| 指标 | 口径 |
|---|---|
| E2E | 客户端请求发送至 SSE 流结束；逐请求 mean/p50/p95/p99，ms |
| TTFT | 客户端请求发送至首个非空文本输出；逐请求 mean/p50/p95/p99，ms |
| TPOT | 各 D Rank 测量窗口内 Scheduler 输出观测间隔按新增 token 归一化；mean/p50/p95/p99，ms |
| TPS | 全局及各 Rank 测量窗口内 Decode token/s |
| MTP 接受率 | 各 Rank 及总计 accepted draft tokens / valid draft tokens，按 token 数加权 |
| KV 传输时间 | N/A（待实现） |

目标 BS 不达标时继续打印已有指标并明确提示。遥测不可用时打印 N/A 和原因；真实 0% 与无 draft 可验证的 N/A 严格区分。跨主机无共同时间基准时仍不捏造全局TPS。

## 已有 Phase2 部署升级

先备份当前 pd_barrier、scripts、pyproject.toml。将新版 ZIP 解压覆盖到原 Phase2 目录（包内不含你的 .env.phase1、barrier.token、结果文件或启动脚本，不需要修改这些配置）。在 Runner、Coordinator、D 实际使用的环境均更新代码；不同容器的目录不共享时需分别复制。

```bash
cd /home/local_kiwi/native_apc_pd_barrier_phase2
python3 -m pip install -e . --no-deps
python3 -m unittest discover -s tests -v
```

仅离线打印旧报告：不需要重启服务或重新压测。

```bash
python3 scripts/show_barrier_metrics.py results/phase2/4321a72c53384bd4a019cdc10e77cd1e/summary.json results/phase2/54932b51904f4520a6594f578bd93906/summary.json results/phase2/36f8138476b7435298aa3d63815c12e4/summary.json
```

旧报告没有 draft 验证计数，所以 MTP 接受率显示 N/A，无法通过已有输出 token 数反推。

要采集新的 MTP 接受率，停止旧 D、旧 Coordinator，再启动 Coordinator 和 D。P/Proxy 配置不变，无需因本次改动重启。确认 D 导入本目录的新代码。新的语义校验加入 make_spec_decoding_stats；如果源码不匹配请提供对应方法适配，不跳过校验。

```bash
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.phase1 \
  --input 8192 --output 1024 --batch-sizes 1,2,4 \
  --window-trim 0.1 --results results/phase2_console
```

## MTP 实现与测试边界

Mixin 观察上游 Scheduler.make_spec_decoding_stats 收到的 draft/accepted 计数，按上游规则扣除 grammar-invalid drafts，随后原样委托给上游方法。采集不依赖上游是否开启 log_stats；没有增加每步设备同步。计数随 DECODE_STEP 异步上传，Coordinator 保留字段。指标采用与 TPS 相同的完整观测区间；最后一轮按照验证器的实际验证计数统计，不拿截断后的客户端 usage 估算接受率，不包含 bonus token。零 draft 表示本窗口无可计算接受率，不自动判定 MTP 已关闭。

127 项 CPU 测试通过，包括表格字段完整性、E2E/TTFT 分位数、低BS保留指标、缺失/无draft/零接受区分、draft token加权汇总、无效draft扣除、上游委托以及Coordinator字段传输和去重。新增 MTP 采集仍需要 A5 实机验证。原用户已跑通的 Phase2 屏障与 Scheduler 输出遥测不等于新增 MTP hook 已在实机验证。

改动集中在 pd_barrier/{reporting,runner,gate,protocol,metrics,verified_api}.py/json，新增 scripts/show_barrier_metrics.py 和 tests/test_phase2_reporting.py。原 load-balance/native 路径未修改。
