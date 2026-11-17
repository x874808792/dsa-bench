# dsa-bench

一个入口、一份 YAML，测试昇腾 vLLM 的 PD 混部 Native APC，以及 Mooncake/KVAF 的 PD 分离 barrier 和 load balance。

本仓库整合原 `native_apc_package`、`native_apc_pd_barrier_phase1/phase2`、`native_apc_pd_barrier_kvaf`。旧目录保存在 Git 历史；不再运行其中的 `.env`/脚本入口。`pd_barrier` Python 包名保留，用于兼容已有服务端 hook。

**验证范围：CPU 单元测试、模拟 HTTP/SSE 后端、调度/容量/传输协议契约。当前版本没有在此开发环境执行昇腾实机性能测试。升级后先运行 BS1 smoke test，再运行正式 sweep。**

## 1. 选择场景

| scenario | 部署与流程 | 负载参数 | 服务端要求 |
|---|---|---|---|
| `native-apc` | PD 混部；独立前缀 1-token warmup，再同 Rank 回放，验证缓存命中 | `batch`：每 Rank 目标请求数 | 启用 APC，返回 cached_tokens；端点亲和或已验证 Rank header |
| `mooncake-barrier` | P Prefill → D 完整 KV Ready → 全局释放 → Decode | `batch`：每 D Rank 目标请求数 | MooncakeConnectorV1、barrier Scheduler hook |
| `mooncake-lb` | proxy 独立选择 P/D，P 完成 Prefill 后将原生 KV metadata 交给 D | `concurrency`、`requests` | Mooncake 原生 PD 协议；不需要 barrier hook |
| `kvaf-barrier` | 保留 D-first rendezvous、generation 校验；D KV Ready 后全局释放 | `batch` | PDKVoffloadConnector、Scheduler 与 KVAF observer hook |
| `kvaf-lb` | 按在途请求数选择 Pᵢ/Dᵢ 配对，D-first 原生握手后执行 | `concurrency`、`requests` | 配对池 PDKVoffloadConnector；trace 开启时需要 observer hook |

- Native APC 并发回放不保证设备同时开始；缓存命中通过 usage 验证。没有 Scheduler 事件时，实际 BS 是 `UNAVAILABLE`。
- Barrier 保证释放前不调度目标 Decode；不保证所有设备同一时刻开始。测量窗口内 BS 未持续达标仍保留结果，标注 `TARGET_NOT_MET`。
- LB 的并发是**全局在途请求上限**，不是每 Rank BS。完成一个请求后补充下一个，直到 requests 用完。`requests=concurrency` 即单波请求。
- KVAF LB 当前是**配对池负载均衡**，不宣称 P/D 完全独立调度。P/D DP 数相等。
- 内置 proxy 的负载依据是本进程观察到的在途请求数，不是 NPU 利用率，也不知道绕过此 proxy 的流量。只运行一个 proxy worker。

## 2. 安装

Python >= 3.11。运行测试的机器不必安装 torch、NPU 驱动或 vLLM。基础客户端只依赖 httpx 和 PyYAML。

```bash
git clone -b refactor/unified-benchmark https://github.com/x874808792/dsa-bench.git
cd dsa-bench
python3 -m pip install -e '.[services,data]'
```

- `[services]`：本机启动 proxy/coordinator 时需要 FastAPI、uvicorn。
- `[data]`：生成合成 token IDs 或对文本 JSONL 分词时需要 transformers。只读取 token-ID JSONL 时可省略。
- P/D 服务端在**实际启动 vLLM 的 Python 环境**安装同一版本。已有 `native-apc-pd-barrier` 分发包时，先停服务，再卸载旧分发包，避免两个 distribution 同时拥有 `pd_barrier`：

```bash
python3 -m pip uninstall native-apc-pd-barrier
python3 -m pip install -e .
python3 -c 'import dsa_bench,pd_barrier; print(dsa_bench.__file__); print(pd_barrier.__file__)'
```

本工具不启动、修改或清理 KVAF CPU server、vLLM/NPU 进程。继续使用你的 launcher 和原生 KVAF 部署脚本。

## 3. 一份配置

```bash
dsa-bench init --scenario kvaf-barrier --config bench.yaml
```

默认初始化 P=141.62.38.12、D=141.62.38.24、DP8/TP1、每 Rank HTTP 8300～8307。修改为你的实际部署即可。

```yaml
version: 1
scenario: kvaf-barrier
model: glm
tokenizer: /home/models/glm5-mtp-4l

topology:
  prefill: {host: 141.62.38.12, port: 8300, dp: 8, tp: 1}
  decode: {host: 141.62.38.24, port: 8300, dp: 8, tp: 1}
proxy:
  url: http://141.62.38.24:1999
barrier:
  url: http://141.62.38.24:1998
data:
  source: synthetic
test:
  input: [8192]
  output: [1024]
  batch: [1, 2, 4]
trace:
  mode: off
```

`host + port + dp` 仅代表每 Rank 一个独立 API 端口，展开为 port+i。跨机器或不连续端口改用：

```yaml
topology:
  decode:
    urls: [http://141.62.38.24:8300, http://141.62.38.24:8301]
    dp: 2
    tp: 1
```

单个 HTTP 服务内部管理 DP 的混部部署：

```yaml
scenario: native-apc
topology:
  mixed:
    url: http://141.62.38.24:9000
    dp: 16
    tp: 1
    routing: header
```

`header` 表示向该端点发送 `X-data-parallel-rank`。必须确保目标分支支持并遵守此 header；健康检查不能证明亲和性。正式请求必须通过缓存命中校验。若每 Rank 独立 HTTP 端点，使用 `urls` 或 `host/port/dp`，无需 header。

切换到 LB 时，删除 `test.batch`，改为：

```yaml
test:
  input: [8192]
  output: [1024]
  concurrency: [8, 16, 32]
  requests: 256
```

切换 scenario 不会把运行中的 Mooncake 变成 KVAF，也不会自动切换已经启动的 proxy。应更换部署配置并重启受影响服务。

### 配置项参考

所有路径相对 **bench.yaml 所在目录**，不是当前工作目录。未知字段、错误类型、冲突的负载参数直接报错。CLI 覆盖只影响本轮，不写回 YAML。

| 字段 | 默认 | 适用/含义 |
|---|---|---|
| `version` | 1 | 配置 schema，目前仅 1 |
| `scenario` | native-apc | 上述五种场景 |
| `model` | glm | API served model 名；预检与 /v1/models 核对 |
| `tokenizer` | 无 | 本地 tokenizer 路径；synthetic/文本 JSONL 必需，token-ID JSONL 可省略 |
| `api_key_env` | OPENAI_API_KEY | 从指定环境变量读取 API key；不把 key 写入结果 |
| `topology.mixed` | 无 | Native APC 服务 |
| `topology.prefill/decode` | 无 | PD 分离 P/D 服务 |
| `topology.<role>.dp` | 必填 | DP Rank 数；不能只根据 HTTP 地址数猜测 |
| `topology.<role>.tp/pp` | 1/1 | 并行策略声明；不修改 vLLM 参数 |
| `topology.<role>.host/port` | 无 | 每 Rank 独立端口简写；与 url/urls 互斥 |
| `topology.<role>.url/urls` | 无 | 单个/显式 HTTP base URL，不带 /v1；与 host/port 互斥 |
| `topology.<role>.routing` | endpoints | endpoints 或 header；header 仅混部单端点 |
| `topology.<role>.max_model_len` | 无 | 可选的服务容量声明，预检 input+output；不是修改服务上下文长度 |
| `proxy.url` | http://127.0.0.1:1999 | PD proxy 对客户端/回调可访问的地址 |
| `proxy.bind` | 0.0.0.0 | 内置 proxy 本机监听地址 |
| `barrier.url` | http://127.0.0.1:1998 | 仅 barrier，D 可访问的 coordinator 地址 |
| `barrier.bind` | 0.0.0.0 | 本机 coordinator 监听地址 |
| `barrier.token_file` | .bench/barrier.token | 仅 barrier，P/D/客户端复用同一 token |
| `data.source` | synthetic | synthetic 或 jsonl |
| `data.path` | 无 | JSONL 文件；jsonl 必填 |
| `data.text_field` | prompt | 文本字段名；无该字段可读取 text |
| `data.length_policy` | exact | exact 要求长度相等；truncate 明确允许截短更长行，不补齐短行 |
| `data.seed` | 1024 | 合成输入随机种子 |
| `test.input/output` | [8192]/[1024] | token 长度列表，组合扫描 |
| `test.batch` | [1] | APC/barrier 每 Rank 目标 BS |
| `test.concurrency` | [1] | LB 全局在途请求上限 |
| `test.requests` | 128 | LB 每 case 总请求数 |
| `test.timeout` | 600 | 秒；请求总时限、LB 测量 wave 时限、barrier 阶段/epoch 时限，不是 token 超时；清理可能再耗时 |
| `test.repeat` | 1 | 每个组合重复次数；结果分别保留，不把重复实验混成一条分位数 |
| `apc.max_uncached` | 512 | 仅 Native APC；至少缓存 max(1,input-max_uncached) 个 token |
| `metrics.trim` | 0.1 | Scheduler/有 token-ID 的客户端输出窗口各裁去 10%；范围 [0,0.5)，不裁 E2E/TTFT/逐请求平均 TPOT |
| `metrics.token_ids` | true | APC/LB 请求 return_token_ids；不支持该扩展时设 false，窗口 TPOT/TPS 将不可用；barrier 使用 Scheduler 计数 |
| `metrics.mtp_urls` | 自动取 mixed/D 端点 | Prometheus base URL；[] 禁用；共享 exporter 只选一个，多个端点必须覆盖不重复 series |
| `trace.mode` | off | off/host/sdk；当前仅 KVAF 支持非 off |
| `trace.directory` | .bench/trace | 服务端落盘根目录，按 deployment session 分目录 |
| `trace.paths` | [] | 本机/共享/已收集 trace 文件或目录；空则扫描 trace.directory |
| `results` | results | 结果根目录 |

没有 GPU memory utilization、KVAF DDR 地址等服务启动参数：这些继续在 vLLM/KVAF 启动脚本中维护，避免重复配置。本工具不会承诺自动发现所有并行参数，无法独立核实的值标成“配置声明”。

## 4. 部署流程

### 4.1 PD 混部 Native APC

1. 正常启动混部 vLLM，启用 `--enable-prefix-caching --enable-prompt-tokens-details`；确保 Rank 亲和路由可用。
2. `dsa-bench init --scenario native-apc`，配置 mixed 地址/DP/TP。
3. 不需要 benchmark proxy/coordinator，也不需要 barrier 补丁。
4. 运行 doctor 和测试。若 cached_tokens 缺失/不足，结果为 FAILED，仍保留客户端观测用于排错，不将其称为有效 APC Decode 性能。

### 4.2 Mooncake/KVAF decode barrier

先在运行 coordinator 的机器（通常 D）生成配置和凭据：

```bash
dsa-bench init --scenario kvaf-barrier --config bench.yaml
# 编辑 IP、DP、TP、模型和 tokenizer 路径
dsa-bench prepare --config bench.yaml
```

`prepare` 创建 `.bench/deployment.json` 和 token，不旋转已有 token/session。生成文件不是第二份手工配置；修改服务相关 YAML 后重新 prepare，再重启受影响服务。

把相同版本代码、bench.yaml、`.bench/deployment.json`、`.bench/barrier.token` 放到 P/D 的同一路径。已有机器各自的 token 不能重新生成。示例（在 D 执行，按实际路径调整）：

```bash
ssh root@141.62.38.12 'mkdir -p /home/local_kiwi/dsa-bench/.bench'
scp bench.yaml root@141.62.38.12:/home/local_kiwi/dsa-bench/
scp .bench/deployment.json .bench/barrier.token \
  root@141.62.38.12:/home/local_kiwi/dsa-bench/.bench/
```

在对应 vLLM Python 环境安装接入，先看 diff，再应用：

```bash
# KVAF 场景：P/D 都执行。原版 Mooncake 场景改 --connector mooncake；D 必需。
dsa-bench install --connector kvaf \
  --ascend-root /home/local_kiwi/vllm-ascend-v0.30.0rc2 --check
dsa-bench install --connector kvaf \
  --ascend-root /home/local_kiwi/vllm-ascend-v0.30.0rc2
```

- Mooncake 修改 platform 的 Scheduler 选择接入。
- KVAF 还在 `bind_pd_backend` 之后接入 observer；不替换 PDKVWorker，不修改 KVAF-Devlop。
- 安装器按 AST 定位函数，保留其他代码，支持识别已知旧 hook 和重复执行。函数结构不匹配会拒绝。
- 安装成功只证明 hook 插入成功；D 启动时仍检查关键 Scheduler 语义指纹、KV 管理器和并行布局。不要删除校验绕过不兼容。

在现有 P/D shell 启动脚本的 Python/vllm 命令之前加入：

```bash
export DSA_BENCH_CONFIG=/home/local_kiwi/dsa-bench/bench.yaml
unset A5_BENCH_KVAF_CONFIG
```

保持原生 Connector/KVAF 配置。每个 launcher 子进程仍必须对应一个 DP Rank：

```bash
export ASCEND_RT_VISIBLE_DEVICES="$1"
# 在 vllm serve 参数中使用 launcher 传入值：
# --port "$2" --data-parallel-size "$3" --data-parallel-rank "$4"
# --data-parallel-address "$5" --data-parallel-rpc-port "$6"
# --tensor-parallel-size "$7" --data-parallel-size-local 1
```

这些是已有启动命令中的替换项，不是一条完整 serve 命令。启动 API 端口必须对应 bench.yaml。KVAF 的 `kv_port` 仍用原生基址（例如 31000），该分支自行按 DP/TP 计算端口，**不要再随 API 端口重复加 Rank**。P 的 decode_endpoints、D 的 cpu_addresses 与初始化 coordinator 继续按原生部署配置。

启动顺序：原生 KVAF CPU/初始化服务（KVAF 场景）→ benchmark services → P/D launcher → doctor → smoke test。

```bash
# 在配置的本机监听端口对应机器启动；只管理本机 benchmark 服务
dsa-bench services start --config bench.yaml
dsa-bench services status --config bench.yaml
# 启动 P/D 后：
dsa-bench doctor --config bench.yaml
```

日志在 `.bench/proxy.log`、`.bench/coordinator.log`；事件自动写入 `.bench/coordinator.jsonl`，不需要手工创建 JSON。也可分别前台运行 `services proxy`、`services coordinator`，适合 systemd/容器托管。

### 4.3 Load balance

```bash
dsa-bench init --scenario mooncake-lb --config bench.yaml
# 或 --scenario kvaf-lb
# 编辑配置
dsa-bench prepare --config bench.yaml
dsa-bench services start --config bench.yaml
# 原生 P/D 正常启动后：
dsa-bench doctor --config bench.yaml
```

LB 不启动 barrier coordinator。Mooncake LB 无需服务端补丁；KVAF LB 的 off 模式也可接原生服务，启用 trace 才必须安装 observer 并在 P/D 导出 DSA_BENCH_CONFIG。若复用已安装 hook 的环境，统一配置会让 LB 跳过 barrier Scheduler。

内置 proxy 支持 `/v1/completions`、token-ID prompt、n=1、stream=true；KVAF 保留 `/v1/metaserver` 回调。外部 proxy 只有满足相同 `/pd/routing`、协议和路由确认契约才可使用，不能只因有 `/v1/completions` 就认为兼容。

### 4.4 停止与恢复

```bash
dsa-bench services stop --config bench.yaml
# 只恢复本安装器修改的文件；后续有用户修改时拒绝覆盖
dsa-bench install --connector kvaf --ascend-root /path/to/vllm-ascend --restore
```

services stop 使用记录的 PID 与 Linux 进程启动标识核对，只停止本工具启动的 proxy/coordinator。它不会停止 P/D。配置切换、服务端代码升级、trace 模式变化后需要重启 P/D 才能加载新 hook。

Coordinator 空闲时重启允许 D 重新注册；活动 epoch 中重启会 fail closed，需要清理/重启 D。KVAF 对端 generation/实例变化应按原生部署要求恢复，必要时同时重启 P，不能跳过 generation 校验。

## 5. 测试命令

```bash
# 预检：后端 health/model、路由、coordinator DP/注册、服务配置标识
dsa-bench doctor --config bench.yaml

# Barrier smoke test
dsa-bench run --config bench.yaml --input 8192 --output 128 --batch 1 --short

# APC 或 barrier，默认 --short
dsa-bench run --config bench.yaml --input 8192,16384 --output 1024 --batch 1,2,4 --repeat 3

# LB，配置中不能留 test.batch
dsa-bench run --config bench.yaml --concurrency 8,16,32 --requests 256 --verbose

# 128Ki 输入是 131072 tokens，不是 128000
# 先保证 vLLM max_model_len 可容纳 input+output 及相关余量，如你环境的 133120。
dsa-bench run --config bench.yaml --input 131072 --output 1024 --batch 16,24,32
```

DP8、最大 BS32 自动生成 256 条独立输入，无需手工生成 prompts 文件。原生 `max_num_seqs` 只有 16 时，BS24/32 会被容量准入拒绝；必须调整服务容量并重新启动，不能只改客户端 batch。HBM、DDR、接收槽位、输出长度/MTP 余量仍可能进一步限制可行 BS。

容量拒绝在发送 Prefill 前发生，记录 `SKIPPED_CAPACITY` 并继续后续 case。其他失败停止后续 case；Ctrl+C 取消在途工作并保留结果。异常后先检查 D 是否 drained，再继续测试。

### 数据集

```yaml
data:
  source: jsonl
  path: prompts/128k.jsonl
  length_policy: exact
```

每行：`{"prompt_token_ids": [123, 456, ...]}`，或 `{"prompt": "文本"}`。文本先用本地 tokenizer 编码，发送 token IDs，不再套聊天模板。

当前保守校验要求不同请求的**首 token ID 不同**，比首个完整 KV block 不同更严格，保证不共享任何完整前缀 block；后面的 token 可以相同。真实数据集可能不满足此条件，将被拒绝，而不是悄悄修改内容。所有请求附加独立 cache_salt；APC warmup/replay 使用同一个 salt，不同 case 使用不同 salt。

合成数据在有效、非特殊 token ID 集中随机生成，种子固定。它用于受控长度/缓存实验，**不代表真实语言负载或真实业务 MTP 接受率**。

## 6. 结果、回显与指标口径

- `--short`：场景、声明拓扑、模型、输入来源/长度、BS/并发、进度、总体指标、trace 阶段汇总。
- `--verbose`：增加完整配置、Rank 指标/客户端 Rank 分组、窗口和 trace Rank 细节。没有真实 Rank 信息不编造分组。
- `--json`：stdout 仅最终机器可读 JSON；进度和诊断到 stderr。
- 展示模式不影响采集。`report` 可以重新展示已有结果，不重新推理。

```bash
dsa-bench report results/<run-id> --verbose
dsa-bench report results/<run-id>/<case-id>/summary.json --json
```

每次运行保存 `config.json`、`index.json`；每 case 保存 `summary.json`、`metrics.csv`、`prompts.jsonl`，barrier 还保存 `events.jsonl` 和原始控制报告。配置不保存 API key 值，但会记录地址、路径及输入数据；结果目录按工作负载隐私要求管理。所有时间单位在字段中明确，缺失指标为 null/N/A，不记为 0。

| 指标 | 采集及计算 |
|---|---|
| E2E | 客户端发送到 SSE 流结束；成功请求逐请求 mean/p50/p95/p99；含排队、Prefill、KV、屏障等待 |
| TTFT | 发送到首个实际输出（text/content/reasoning/reasoning_content 或有效输出 token IDs）；忽略角色/空事件 |
| TPOT / client | 每请求 `(最后非空输出时刻 - 首个输出时刻)/(usage completion_tokens - 1)`；输出<=1 时 N/A；SSE 合并会影响该观察值 |
| TPOT / SSE 窗口 | 仅有完整真实 token-ID 计数时：窗口内相邻输出事件间隔 / 本次新增 token 数，再汇总请求×输出事件样本；不把 chunk 当 token |
| TPOT / Scheduler | barrier 的 Scheduler update_from_output 记录 committed token delta；相邻观测间隔 / 每请求新增 token；总体合并 Rank 原始样本，不平均 Rank p95/p99 |
| TPS / E2E 输出 | 成功输出 token 总量 / 最早请求发送到最晚请求结束；失败请求时间仍进入观察范围，失败率另列 |
| TPS / 客户端输出窗口 | 全体请求输出跨度裁剪窗口内完整事件间隔的新增 token 总数 / 窗口时长；可能含排队空隙/P 工作，**不是 Scheduler Decode TPS** |
| TPS / Decode 窗口 | barrier 有完整 Rank 遥测与已验证同一主机时钟域时，公共窗口 token 总量 / 时长；跨主机未验证时不计算假对齐全局 TPS |
| MTP / Scheduler | barrier 窗口内 accepted draft tokens / 有效 draft tokens；排除 grammar-invalid draft，不含 bonus，按 token 加权 |
| MTP / Prometheus | APC/LB 测量前后 token counters 差分；可用 accepted-per-position 求和补充 accepted；没有 draft token 分母不猜 num_speculative_tokens；排除 APC warmup，但包含同 exporter 其他流量 |
| 实际 BS | barrier Scheduler 输出的 batch 分布和目标步占比；APC/LB 无服务端样本时 N/A；目标 BS 和客户端并发不等价 |

Scheduler 窗口是各请求输出区间交集再裁剪；客户端 SSE 窗口是全 wave 输出跨度再裁剪，二者不可直接混比。MTP 一次返回多个 token，归一化 TPOT 不是逐 token 的设备发射时间。

Prometheus 默认探测 mixed/D API 端点的 `/metrics`。多个 URL 出现重复 series 会拒绝聚合；可配置唯一集群 exporter 或确实不重叠的 exporter。只有私有 Scheduler 的输出事件才可支持 barrier 的精细窗口指标；不要用 `1/总体TPOT` 冒充多请求系统 TPS。

正确性状态与遥测/BS 状态分开。客户端观测存在不代表 APC 验证成功；barrier PASS 不代表每个指标可用。BS 未达标不把已有性能数据删除。

## 7. KV trace

```yaml
trace:
  mode: host       # off / host / sdk
  directory: /home/local_kiwi/kvaf_trace
  paths: []        # 若用收集目录，在这里填写；否则扫描 directory
```

- `off`：关闭细粒度 trace；barrier 必要的调度与容量事件仍有开销。
- `host`：采集 P 排队/生产等待/控制 RPC，D pull/等待/提交/目录发布等主机调用时段；异步 JSONL 写入。
- `sdk`：在 host 基础上，复用 KVAF `batch_get_raw_addr(profile=True)` 返回的原生 profile。需要对应 SDK 支持；不会自动开启远端 K 节点 profiling。

修改模式后：重新 `prepare`，同步 YAML/deployment/token 到 P/D，**重启 P/D**。客户端 CLI 不能为已运行进程动态装载 trace。

trace 按 deployment session 写入 `<directory>/<session-id>/P-<rank>-<pid>.jsonl` / D 文件；事件包含 session、role、rank 和已有请求/层/分块上下文。case 汇总按请求 ID 中的 case UUID 过滤，无法归属的事件计入 unmatched，不伪造归属。

本地/共享目录会在测试后自动汇总；远端 P 文件需要收集。示例：

```bash
mkdir -p collected/P collected/D
# 将对应 session 文件复制到这里，保留 P-/D- 文件名
scp 'root@141.62.38.12:/home/local_kiwi/kvaf_trace/<session-id>/*.jsonl' collected/P/
cp /home/local_kiwi/kvaf_trace/<session-id>/*.jsonl collected/D/
dsa-bench report results/<run-id> --trace-path collected --verbose
```

离线 report 不覆盖原始 summary，只重新计算并展示；`--json > report-with-trace.json` 可导出。缺 P/D 文件显示 PARTIAL/UNAVAILABLE。`COLLECTED` 仅说明已收到双侧事件，不证明覆盖所有 Rank/层；coverage 列出实际覆盖，丢事件计数是文件范围。

阶段显示 count/mean/p50/p95/p99/max、路径字节数、SDK profile、丢事件数。**嵌套/并行 host spans 不相加**；REQUEST_KV_READY 是发布函数耗时，不是总 KV 传输耗时；不同主机 monotonic 时间不能相减。没有真实设备传输时间时不输出“纯网络带宽”。

trace 会产生计时、Python 包装、队列和 IO 开销。正式性能基线使用 off；用相同配置单独跑 host/sdk 对比。当前不自动评估开销百分比，不自动采集远端 K 节点。

## 8. 兼容性及局限

- 当前 barrier 仅适配已经验证的 vLLM/vLLM-Ascend RC2 Scheduler/AsyncScheduler/RecomputeScheduler/AsyncRecomputeScheduler，TP=PP=PCP=DCP=1、支持的 FullAttentionManager 共享 block pool。更多布局需要新 adapter 和实机验证。
- `platform.py`/`connector.py` 不变不代表兼容：Scheduler、KV manager、request/output 结构、KVAF runtime/SDK 的语义也重要。保留关键方法 AST 指纹检查，注释/格式变化不会改变该指纹；关键语义变更需人工适配。
- 安装器只插入 hook、不整文件覆盖；运行时接口检查仍是保护。未知关键 barrier 语义必须拒绝运行；缺少可选指标只能降为 N/A。
- Native APC/LB 当前通过客户端 SSE/token IDs 和 Prometheus 统计，不自动给任意 vLLM 分支装通用 Scheduler collector。因此这些场景不会输出伪造的服务端实际 Batch/Decode TPS。
- KVAF 请求外部 ID 的 `cmpl-<request_id>-0` 映射、generation、D-first 回调仍是此分支协议契约，升级前需做 smoke test。
- KVAF trace observer 依赖已验证 runtime/receiver/sender 方法及 DDR slot 语义；SDK 变化不保证自动兼容。没有修改 KVAF-Devlop 源文件。
- 合成输入首 token 唯一是一项保守约束，当前不接受首 token 相同但首 block 不同的数据集。每个 case 全量构建 prompts，128Ki×高并发需要足够客户端 RAM/磁盘。
- barrier 一次只运行一个 epoch；为稳定容量和 APC/MTP 归属，使用独占实例。不会自动清空其他业务缓存、杀其他进程或降小 BS 来得到“成功”。
- 内置服务当前使用 HTTP、单 proxy worker。HTTPS/访问控制由现有反向代理或受控网络提供，API key 可转发；coordinator 使用独立 token。
- 结果中 partial/失败的性能可用于排错，不能与完整成功实验直接比较。当前不提供 SLO goodput、速率分布或跨主机时钟校准。

## 9. 测试与代码布局

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest -q
python3 -m compileall -q dsa_bench pd_barrier
```

测试包含五种流程的 CPU 模拟协议、MTP 多 token 输出、重复 exporter、APC hit 缺失、容量不足、部分 KV、释放顺序、Batch 未达标、跨主机时钟、错误/取消清理、安装幂等和恢复保护。CPU 测试不证明 NPU 正确性或性能无回退。

实机验收建议每种场景先 8Ki/128、BS1 或并发2，再 8Ki/1024 扫描；检查 usage、缓存命中、完整遥测、实际 BS、MTP 计数与 trace off/host 差异；最后增加长输入/高 BS。保留升级前后配置、版本、结果作对比。

- `dsa_bench/`：统一 CLI、配置、输入、工作流、proxy、客户端指标、报告、部署接入。
- `pd_barrier/`：保留并复用的 Scheduler gate、容量/控制协议、KVAF observer 和服务端指标；旧 Python import 路径继续可用。
- `tests/`：独立 CPU 测试，无需 NPU。

仅维护本 README；不再维护 phase 专用入口和多份操作文档。
