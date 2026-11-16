# PD Barrier Phase 2：部署、口径及测试

本包基于 Phase1 增加 Scheduler 输出观测指标。**BS 不达标不会中断测试，不删除性能结果**。首轮 BS 同样只记录，不再抛 ACTUAL_FIRST_BATCH_MISMATCH。

## 实现内容和边界

- 每次 Scheduler 处理模型输出后，按请求实际追加的 output_token_ids 计数，支持一次追加多个 MTP token。不把 SSE chunk 当 token。
- Coordinator 保留逐步 D_DECODE_STEP；重发按 rank + step_seq 去重；最终 FINISHED 后的尾部遥测仍可入库，排空后再汇总。
- 同一主机、相同 boot/time namespace 的各 Rank 使用可比 monotonic 时钟。共同窗口为所有请求首个非空输出观测的最晚时刻到最后非空观测的最早时刻，然后两端各裁 10%。可用 --window-trim 修改。
- 不同主机没有可验证的共同时间基准时，只报告 rank-local 窗口；全局 TPS 为 null，明确说明原因。不拿 Coordinator 收包时间代替引擎时间。
- BS 统计覆盖窗口内每个非空调度输出观测：目标值、实际分布、按 step 的达标比例。TARGET_NOT_MET 保留指标；窗口外启动/收尾不参与判定。
- TPS = 完整落入窗口的观测区间中实际输出 token 数 / 窗口时长。边界区间不插值，故可能存在少量保守低估。
- TPOT 样本 = 相邻输出观测间隔 / 本次该请求新增 token 数；仅使用该请求在两个相邻观测中均存在的区间。报告 mean/p50/p95/p99。字段命名 tpot_observation_normalized_ms：这是 host Scheduler 观测口径，MTP 场景下不能解释为每个 token 的设备发射间隔分位数。
- 保留客户端 usage、TTFT、E2E；JSON/CSV/HTML 同时落盘，可用原始事件重新校验。
- 容量拒绝仍按 Input+Output+MTP/在途裕量+Block 对齐预检。默认失败退出；显式 --skip-capacity-insufficient 只跳过 /epochs 返回的容量拒绝并继续 sweep，不自动降低 BS。
- 本包没有完成 Worker/NPU 精确计时、PD 分段传输计时和 Layerwise 运行适配。这些字段保持 null/说明，不生成估算值冒充真实采样；仍仅支持已验证的 Bulk Pull 路径。因此本包是 Phase2 指标核心实现，不应宣称此前全部 Phase2 设计已交付。
- 现有 mixed/native 和 load-balance 文件维持基线实现；需要你原本的 scripts/benchmark.py，包内不重建该文件。

## 从已跑通的 Phase1 升级

在每台运行 Runner、Coordinator、D 的环境分别解压新目录，不覆盖原目录：

```bash
cd /home/local_kiwi
unzip native_apc_pd_barrier_phase2.zip
cd native_apc_pd_barrier_phase2
python3 -m pip install -e . --no-deps
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -v
```

将旧目录的 .env.phase1、barrier.token、d_kv_dp2_barrier.json 和你实际使用的 prompts 文件复制至新目录。token 是现有私密文件，本包不包含 token。修改 .env.phase1 中 token/prompts 的绝对路径到新目录；D 启动脚本若引用旧 KV JSON 路径，也同步修改。JSON 中 url/token/rank_base 保持已跑通值。各机所用 token 必须一致。

安装依赖必须使用启动 vLLM 的同一个 Python 环境。确认：

```bash
python3 -c 'import pd_barrier; print(pd_barrier.__file__)'
```

应显示新目录。Phase1 已安装的 Ascend Scheduler 选择钩子可以继续使用，不重复修改上游文件。新增对 update_from_output 的源码语义校验；若提示 differs from verified，请提供实际源码适配，不删除校验。

**停止旧 Coordinator 和 D，再启动新 Coordinator 和 D。** 已加载旧 Python 模块的服务不会随 pip 安装自动更新。P、Proxy 的协议和启动配置不变，可保留现有已跑通服务。

```bash
mkdir -p logs results
nohup python3 -u -m pd_barrier.server \
  --host 0.0.0.0 --port 1998 --dp-size 2 \
  --token-file /home/local_kiwi/native_apc_pd_barrier_phase2/barrier.token \
  --events /home/local_kiwi/native_apc_pd_barrier_phase2/results/coordinator.jsonl \
  > logs/coordinator.log 2>&1 &
echo $! > logs/coordinator.pid
```

随后用已经跑通的 D launch 脚本启动两 Rank。卡号选择不变。确认两 Rank 的 PD_BARRIER_REGISTERED / PD_BARRIER_SCHEDULER_ACTIVE，且没有 CONTROL_ERROR。不要同时启动两个 Coordinator 占用1998。

## 实机验证

```bash
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.phase1 \
  --input 8192 --output 1024 --batch-sizes 1,2,4 \
  --window-trim 0.1 --results results/phase2
```

每组目录输出 summary.json / events.jsonl / metrics.csv / report.html，并在终端自动打印性能表。

```bash
python3 scripts/validate_barrier_report.py results/phase2/<epoch-id>/summary.json
```

验收区分：

1. status=PASSED 表示屏障/请求完成/usage 正确性通过。
2. performance.per_rank 各 Rank 为 AVAILABLE，且独立校验通过，才表示性能遥测可用；缺失时保留报告，校验工具非零退出。
3. TARGET_MET 或 TARGET_NOT_MET 都可保留指标；后者显式标注未在测量窗口内持续达到目标 batch，独立校验不会因此失败。
4. 同主机 DP2 完整遥测时 global_decode_tps 应有值；跨主机没有共同 clock 时 null 属于明确限制。
5. BS33 容量负例继续拒绝；需要扫后续组时加 --skip-capacity-insufficient。容量拒绝不代表实现错误，也不产生性能值。

## 测试范围

新增 tests/test_phase2_metrics.py：完整BS、窗口内低BS保留结果、窗口外低BS不误报、MTP批量token、遥测缺失/计数损坏、跨主机时钟、真实Mixin输出hook在释放请求后的计数、最终遥测尾部保留和重发去重。另更新原 gate 测试，验证低首轮BS继续派发。现有控制面、Proxy和基线回归测试一起运行。

CPU测试包含模拟的服务失败日志，这是故障注入测试，不代表测试套件失败。以最终 unittest OK/退出码为准。没有在本开发环境进行 A5/NPU 实机性能或采集开销验证，建议与同配置 Phase1 总耗时对照；每步遥测会产生额外CPU和控制通道负载。
