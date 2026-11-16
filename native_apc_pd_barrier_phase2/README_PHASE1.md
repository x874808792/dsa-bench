> 历史 Phase1 文档，仅供背景参考。当前安装、BS判定和指标口径以 README_PHASE2.md 为准。

# Native APC — PD Decode Barrier Phase 1

这是基于 `load_balance_decode_tps_fix` 的新增模式代码与测试覆盖包。它提供可以部署联调的 Phase 1 实现；**已完成 CPU 离线测试，尚未在 A5 / GLM-5.3 / Mooncake 实机上验证**。不能把离线 PASS 当作 NPU 端验收。

新模式：`--pd-disag --pd-mode decode-barrier`。现有 `load-balance` 的请求引擎和指标计算文件保持基线原样。统一入口不再开放旧 `round-robin` / `dp-rank`；没有加入 Round-Robin Wave-based。包内旧辅助文件和相关回归测试来自指定基线，仅供兼容性回归。

本包的 `decode-barrier` 可独立运行。PD 混部和原 Load Balance 仍依赖你已有的 `scripts/benchmark.py`，本包不包含、不重建该文件。部署到现有 `native_apc_package` 时保留它及原 `.env`。

## 1. 本轮实现范围

| 内容 | 实现方式 |
|---|---|
| 固定配对 | Proxy 启动列表第 i 个 P Endpoint 对应第 i 个 D Endpoint，`P_i → D_i`；每个 D 恰好 BS 个请求 |
| 支持规模 | 配置化 DP；离线验证 DP8/DP16 的完整请求集合与屏障状态机 |
| 全局屏障 | 独立、单进程 Coordinator；全部请求 KV Ready 后，Runner 发出唯一 RELEASE |
| 真正控制执行 | D Scheduler 的远端 KV 状态晋升路径被 gate 拦住，禁止提前提交模型计算 |
| 容量 | 从实际 KV Manager 读取各组 block_size / free blocks，计入 Input、Output、MTP、在途 token 和水位 |
| KV 驻留 | 等待期间保留原请求和原分配块，不消费 `finished_recving` 标记、不提前释放引用 |
| 失败 | 容量不足、Rank 错配、重复请求、收取失败、超时、取消、短输出、抢占均使测试无效 |
| 清理 | 复用上游 `finish_requests` / 延迟释放机制；仍在 DMA 的 Block 不强制回收；下一轮等待所有 DRAINED |
| 可观测性 | Coordinator JSONL、逐请求 KV Ready、首次 Scheduler 调度、完成及错误；可复核的 summary |
| Layerwise 兼容准备 | schema 预留 layer_id / chunk_id / task_id；本轮只允许 Bulk Pull，不宣称已适配 Layerwise |

容量预留采用**专用 D 实例上的独占准入额度**，不是预先创建假的请求、占用物理块。预检按无共享缓存的完整长度做保守上界；实际传输块仍由 vLLM 正常分配并由请求持有。启用 Barrier 的 D 实例仅接受当前 manifest 中的请求。若出现抢占、同步加载或本地 APC 绕过远端等待等未支持路径，立即判无效，必要时要求重启 D。

## 2. 实际时序

1. 启动 Coordinator，D Scheduler 注册自身 Rank 和容量。
2. Runner 检查 Proxy P/D Endpoint 表、D 注册、输入长度和容量，创建唯一 Epoch。
3. 所有 D 确认容量额度并缓存 manifest，再分别确认 ARMED，之后 Runner 才发送请求，消除启动竞态。
4. P 各自 Prefill 完成即按正常流程触发 D 拉取，准备阶段允许不同请求重叠。
5. D 获得 Connector 的**整请求 finished_recving**，校验无接收失败、KV 覆盖完整，再报告 Ready；暂不调用原状态晋升方法。
6. Coordinator 收齐全部 Ready，Runner 统一 RELEASE；D 观察 RELEASE 后调用原晋升逻辑。
7. D 首轮实际 SchedulerOutput 必须包含该 Rank 目标 BS 个请求；全部完成、客户端 usage 校验通过并清理完成后才进入下一组。

这里“统一释放”是同一个 Epoch 的逻辑屏障。控制通道默认每 10ms 轮询，存在网络和调度偏差；**不承诺 NPU Kernel 同时起跑**。`D_FIRST_SCHEDULED` 是 CPU Scheduler 已生成的调度输出时间，不是 Worker/NPU 执行时间。后续阶段再加入 Worker 时间戳及共同 Decode 窗口指标。

## 3. 适配边界与版本校验

当前允许：

- `MooncakeConnectorV1`、`kv_consumer`、Bulk Pull。
- 每个 P/D 实例 TP1；D 的 PP/PCP/DCP 也为 1。
- Proxy 的 P/D Endpoint 数量相同，每个 Endpoint 对应一个明确 EngineCore。不能把同一个会再次负载均衡的总 API 地址重复写成多个 Rank。
- FullAttentionManager 管理的 KV 组，包括采用该 Manager 的 MLA/Indexer 组；多个组必须共享当前 Block Pool。状态缓存、环形缓存、SWA 或其他自定义 Manager 会明确拒绝，避免错误算量。
- 原生 Scheduler / AsyncScheduler，以及 Ascend RecomputeScheduler / AsyncRecomputeScheduler。保留原异步调度及 Recompute 基类，不偷偷关闭 async。
- Input 必须按各 KV 组 block_size 对齐；正式请求不做 APC warmup。

核对源码：

- [vLLM Scheduler v0.30.0rc2](https://github.com/vllm-project/vllm/blob/v0.30.0rc2/vllm/v1/core/sched/scheduler.py)，Git blob `daf2b316d0754e21fd43b9f2e811c9c2c504802f`。
- [vLLM Ascend release](https://github.com/vllm-project/vllm-ascend/tree/releases/v0.30.0rc2)，读取时 commit `7d825229c77025cfb185a010c25819c1214b9450`。
- [MooncakeConnector](https://github.com/vllm-project/vllm-ascend/blob/7d825229c77025cfb185a010c25819c1214b9450/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py)。

版本标签相同不保证文件相同。安装器检查 `platform.py` 的 SHA256；D 启动时检查 8 个关键 Scheduler 方法的语义指纹。若提示 `differs from verified RC2`，先提供服务器的对应源码做适配，**不要删除校验强行运行**。测试桩不会替你证明服务器 Python 包和上述代码一致。

## 4. 安装

解压后进入包目录。先在 CPU 或服务器运行测试：

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -v
```

将包中 `pd_barrier/`、`pyproject.toml`、`scripts/`、`examples/` 合并到现有项目；保留你原来的 `scripts/benchmark.py` 和 `.env`。不要直接清空原项目。

在 Runner / Coordinator / D 节点的实际 vLLM Python 环境中安装：

```bash
python3 -m pip install -e . --no-deps
```

在 **D 节点**的实际 vllm-ascend 源码目录安装选择钩子：

```bash
python3 scripts/install_ascend_barrier.py --ascend-root /path/to/vllm-ascend
```

钩子只有 3 行逻辑，位于 Ascend 原有 Scheduler 选择完成之后。未配置 `benchmark_barrier` 时立即返回。无需复制整个 `vllm/v1/core/sched/scheduler.py`。审查用 diff 在 `patches/ascend_barrier.patch`。

补丁不会影响已运行的进程，必须重新启动 D。P 服务继续沿用现有已跑通的 Mooncake Bulk Pull 启动配置。

## 5. 启动 Coordinator

在 Proxy 所在节点创建共享控制凭据，并将同一文件复制到 D 节点及 Runner 节点：

```bash
python3 -c 'import secrets; from pathlib import Path; p=Path("barrier.token"); p.write_text(secrets.token_urlsafe(32)); p.chmod(0o600)'
python3 -m pd_barrier.server \
  --host 0.0.0.0 --port 1998 --dp-size 8 \
  --token-file ./barrier.token --events ./results/coordinator.jsonl
```

D 必须能访问此地址。示例 IP `141.62.38.24` 延续原部署，但请以实际部署地址为准。Coordinator 使用单进程，不能放进多个互不共享状态的 Proxy Worker 中。中途重启 Coordinator 会丢失 epoch；重启后应重新启动 D，重新进行本轮测试。

## 6. 给 D 的现有 KV 配置加入屏障

先把原本 D 的 `--kv-transfer-config` JSON 保存为 `d_kv_base.json`，必须保留已有网络、Connector 及缓存参数。示例只是结构：

```json
{
  "kv_connector": "MooncakeConnectorV1",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {}
}
```

对于每个端口启动一个独立 EngineCore 的部署，为 D0 生成配置：

```bash
python3 scripts/make_barrier_kv_config.py \
  --base d_kv_base.json \
  --url http://141.62.38.24:1998 --token-file ./barrier.token \
  --rank 0 --output d_kv_rank0.json
```

D1…D7 分别使用 `--rank 1`…`--rank 7`。将各自 JSON 的内容传给原 D 启动命令的 `--kv-transfer-config`，其他模型、MTP、图模式等参数继续采用已跑通配置。

```bash
# 在原 vllm serve 参数中替换该一项，以下不是完整启动命令：
--kv-transfer-config "$(cat d_kv_rank0.json)"
```

如果启动器真正为多个 EngineCore 设置了全局 `data_parallel_rank=0..7`，可以统一生成 `--rank-base 0` 的配置，此时实际屏障 Rank = rank_base + data_parallel_rank。**不要给多个独立 rank=0 的进程共用此配置**；那会报重复 Rank。

每个 D 日志必须出现：

```text
PD_BARRIER_SCHEDULER_ACTIVE rank=0 class=BarrierAsyncScheduler capacity=...
```

使用 Recompute 时类名会是 `BarrierAsyncRecomputeScheduler`。Runner 会检查全部 D 已注册，否则不提交测试请求。

## 7. Proxy 与一一配对

使用本包的：

```text
examples/disaggregated_prefill_v1/load_balance_proxy_server_example_pd.py
```

沿用原 Proxy 启动命令，将 P/D 启动列表按配对顺序列出：第 0 项 P0/D0，第 1 项 P1/D1，以此类推。修改内容是保留 barrier 元数据、校验配对和禁用本轮重试；Load Balance 不带 barrier 元数据，保留原路径。

```bash
curl -s http://141.62.38.24:1999/pd/routing
```

检查返回 `policy=explicit-endpoint-rank`，P/D 各 8 项且 available=true。P 不是固定 P0；每个请求都携带相同的 `X-PD-Prefill-Rank` 和 `X-PD-Decode-Rank`。

## 8. 准备输入与 .env

可直接使用 JSONL：每行 `{"prompt_token_ids":[...]}`；或者 `{"prompt":"..."}` / `{"text":"..."}`，后两种需要 `--tokenizer /本地模型目录`。每条长度至少是本轮 Input，每个请求使用不同的行。不会补齐短输入，也不会静默重复已有行。

提供了独立前缀的合成 token 输入工具，用于严格长度性能测试，不代表自然文本质量测试：

```bash
python3 scripts/prepare_barrier_prompts.py \
  --tokenizer /path/to/GLM-5.3 --input 8192 --count 32 \
  --output prompts/barrier-8k-32.jsonl
```

合成输入第一 token 各不相同；真实数据则检查每个 KV 组的首个 Block 不相同。每个请求还使用独立 cache_salt，阻止跨请求及跨测试组的本地 APC 命中绕过远端加载。P/D 转发保持同一 salt。

将 `.env.phase1.example` 复制成独立 `.env.phase1` 并修改地址、凭据路径、数据集路径。它不是原 `.env` 的完整替代品。

```dotenv
SERVED_MODEL_NAME=glm
DECODE_DP_SIZE=8
A5_BENCH_PD_PROXY_URL=http://141.62.38.24:1999
A5_BENCH_BARRIER_URL=http://141.62.38.24:1998
A5_BENCH_BARRIER_TOKEN_FILE=/home/kiwi/native_apc_package/barrier.token
A5_BENCH_PROMPTS_JSONL=/home/kiwi/native_apc_package/prompts/barrier-8k-32.jsonl
A5_BENCH_TIMEOUT_SECONDS=600
```

`A5_BENCH_TIMEOUT_SECONDS` 是一轮 Epoch 的准备与执行总期限，包含屏障等待；不是固定休眠间隔。默认心跳失联门限在 D 为 5 秒、协调器为 10 秒。

## 9. 真机验收命令

先 DP8、BS1、8Ki/128，再提升 BS。你保证 P/D 一一对应后不需要回到 P1/D2 的不对称配置。

```bash
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.phase1 \
  --input 8192 --output 128 --batch-sizes 1

python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.phase1 \
  --input 8192 --output 1024 --batch-sizes 1,2,4
```

128Ki/1Ki、DP8、BS4 需要至少 32 条足够长的数据：

```bash
python3 scripts/prepare_barrier_prompts.py \
  --tokenizer /path/to/GLM-5.3 --input 131072 --count 32 \
  --output prompts/barrier-128k-32.jsonl

python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.phase1 \
  --prompts-jsonl prompts/barrier-128k-32.jsonl \
  --input 131072 --output 1024 --batch-sizes 1,2,4
```

支持 `--input 8192,131072 --output 128,1024 --batch-sizes 1,2`，取笛卡尔积。Barrier Runner 不会修改 `.env`，也不会重启服务；D 已启动的 max_model_len / max_num_seqs 必须容纳该测试。下一组要等上一组完全清理，没有人为固定 warmup 间隔。

扩展 DP16：Coordinator `--dp-size 16`，P/D Endpoint 各 16，D Rank 0..15，Runner `DECODE_DP_SIZE=16`；BS4 数据集需至少 64 条。DP16 状态机已离线覆盖，16 实例硬件联调仍待执行。

## 10. 输出及验收标准

每轮生成：

- `results/pd_barrier_phase1/<epoch_id>/summary.json`：配置、路由、容量信息、客户端 usage、TTFT/E2E、判定。
- 同目录 `events.jsonl`：原始协调事件和 D 来源时钟域/时间戳。
- Coordinator 自己的 JSONL：跨测试组保留。

复核结果：

```bash
python3 scripts/validate_barrier_report.py results/pd_barrier_phase1/<epoch_id>/summary.json
```

必须同时满足：所有请求 P_i/D_i 匹配、每 Rank 数量恰好 BS、全部 KV Ready 事件在 RELEASE 之前、首次 Scheduler 调度在 RELEASE 之后、首轮 Scheduler Batch=目标 BS、每条 usage 精确匹配 Input/Output、全部 D 清理完毕。

Phase 1 不输出新模式的 Decode TPOT/TPS/MTP 数值；这些字段为 null，并标明后续实现。保留的客户端 TTFT 包含 P、传输、屏障等待，不是纯 Decode TTFT。不会把 SSE chunk 当作 token，不会把主机 monotonic 时间戳跨机器直接相减。六阶段传输耗时与 Layerwise 事件是后续任务，本包只建立关联结构和 full-request ready 证据。

## 11. 故障与回退

| 错误 | 处理 |
|---|---|
| `CAPACITY_INSUFFICIENT` | 降低 BS/Input/Output 或调整实际服务容量；不要跳过检查 |
| `D barrier scheduler registration missing` | 检查 D 启动日志、配置、插件安装、Coordinator 连通性和 rank |
| `REMOTE_KV_INCOMPLETE` | 检查输入 Block 对齐及 Connector 的远端命中长度，提供日志定位 |
| `ACTUAL_FIRST_BATCH_MISMATCH` | 检查 token budget / max_num_seqs / 调度器限制；本轮无效 |
| `PREEMPTION_INVALIDATES_RESERVED_EPOCH` | 本轮无效，检查容量及是否有旁路请求，重启 D |
| `UNSUPPORTED_PATH` | 检查本地 APC、同步加载或未适配 Connector；重启 D，不把结果当成功 |
| `EPOCH_TIMEOUT` / lease expired | 检查 P、D、传输及 Coordinator；中止后检查正常 DMA 清理，恢复前重启相关服务 |
| `DRAIN_TIMEOUT` | 不继续下一组，检查延迟释放 / 传输未完成；重启 D 后重建 Coordinator |
| source fingerprint mismatch | 按服务器实际源码重新适配；保留报错及文件版本 |

本轮禁止自动重试和重新路由，避免一个逻辑请求落到其他 Rank 或重复占用名额。P 端传输资源的取消/超时释放仍由原 Mooncake 生命周期负责，包内不会越过 Connector 强制释放仍在传输的内存。

恢复 Load Balance：从 D KV 配置移除 `benchmark_barrier`，重启 D；继续用原命令：

```bash
python3 scripts/benchmark_native_apc.py --pd-disag --pd-mode load-balance \
  --input 8192 --output 1024 --batch-sizes 1,2
```

如需撤销 Ascend 文件钩子：

```bash
python3 scripts/install_ascend_barrier.py --ascend-root /path/to/vllm-ascend --restore
```

安装器保留原文件；若安装后你又改了 platform.py，回退会拒绝覆盖，以免丢失其他改动。
