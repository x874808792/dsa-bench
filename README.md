# dsa-bench：昇腾推理与 KV 传输性能测试

本工具用于测试 vLLM-Ascend 的推理性能：既可以测试 Prefill 和 Decode 在一起运行的服务，也可以测试二者分别部署的服务；使用 Mooncake 或 KVAF 做 PD 分离时，还可以记录 KV 从哪里读、传了多少字节、何时能开始 Decode。

## 目录

1. [先认识术语和机器分工](#terms)
2. [选择测试场景及理解实现原理](#scenarios)
3. [安装 benchmark](#install)
4. [benchmark 会修改 vLLM 和 KVAF 的什么代码](#patches)
5. [配置文件怎么填写](#config)
6. [部署和测试：PD 混部 Native APC](#native)
7. [部署和测试：PD 分离 Load Balance](#lb)
8. [部署和测试：PD 分离 Barrier](#barrier)
9. [开启、收集和分析 KV trace](#trace)
10. [推理性能指标：含义、采集和比较方法](#metrics)
11. [KV trace 指标字典](#trace-metrics)
12. [结果文件、状态和常见问题](#results)
13. [停止服务、关闭采集和卸载补丁](#restore)
14. [完整配置项参考](#reference)
15. [适配范围、测试与代码位置](#compatibility)

常用入口：[定长混部配置](#native-fixed) · [变长混部与计划回放](#native-varlen) · [两种 LB 配置](#lb-configs) · [两种 Barrier 配置](#barrier) · [实测结果怎么读](#measured-examples)

第一次部署时，在客户端安装 benchmark，然后用 `init` 生成所选场景的 YAML。在 YAML 里填写真实模型名和端口。PD 分离还需要执行 `prepare`，并在 proxy 所在机器启动本场景的附加服务。模型和 P/D 服务仍由你现有的 launcher 启动。最后运行 `doctor` 和 `run`。下面各章给出了这些步骤的具体命令。

第一次使用可以从 8192 个输入 token、128 个输出 token 开始。先确认请求成功、Rank 路由和采集结果符合预期，再增加输入长度和并发。

<a id="terms"></a>
## 1. 先认识术语和机器分工

### 1.1 推理和 KV 存在哪里

| 名词 | 在本工具中的意思 |
|---|---|
| Prefill / P | 处理输入提示词、生成初始 KV cache 的阶段；P 节点专门承担这部分工作 |
| Decode / D | 在已有上下文上持续生成输出 token 的阶段；D 节点承担这部分工作 |
| Token | 模型处理文本的基本单位；输入长度、输出长度都按 token 数计算，不按汉字数计算 |
| KV cache / KV | 模型为已处理 token 保存的中间数据；复用它可以避免重复计算历史上下文 |
| HBM | NPU 上的高带宽内存 |
| DDR 池 / K 节点 | KVAF 使用的鲲鹏 CPU 内存池；K 节点接收和保存卸载的主 KV |
| 主 KV | 本项目 KVAF 路径中进入 DDR 池、Decode 时按需回读的数据 |
| PD NPU 接收路径 | P HBM 到 D HBM 的接收路径，承载框架交给该路径的 KV 数据；与主 KV 入 DDR 池分开统计 |
| PD 混部 | 同一组推理实例同时承担 Prefill 和 Decode |
| PD 分离 | P、D 使用不同的推理实例，通过 Connector 传递 KV 或其位置描述 |
| Connector | vLLM 中负责衔接 KV 发送与接收的组件；本工具支持 MooncakeConnectorV1 和 KVAF 的 PDKVoffloadConnector |

KVAF 的三条观察路径是：**P HBM → K DDR 入库、P HBM → D HBM 接收、K DDR → D Decode 回读**。它们对应三个 trace 选项，不是三个不同的推理服务。

### 1.2 请求、并行和测试负载

| 名词 | 含义与例子 |
|---|---|
| DP / DP Rank | 数据并行及其编号；DP8 表示 8 个处理请求的并行实例，Rank 通常为 0～7 |
| TP | 张量并行；TP8 表示一个模型实例的计算分布在 8 张卡上。DP Rank 不总等于一张卡 |
| PP | 流水线并行。本工具当前 barrier 适配要求 TP=PP=1 |
| BS / batch | 本工具 APC/barrier 配置中的 `batch` 是**每个 D 或混部 Rank 的目标请求数**。DP8、batch=2 对应总共 16 条请求；TP1 时才可近似称为“每卡 BS2” |
| concurrency | LB 场景的**全局在途请求上限**。DP8、concurrency=16 不保证每个 Rank 都有 2 条请求 |
| requests | LB 一个测试组合要发送的总请求数；例如 concurrency=16、requests=256，保持最多 16 条在途，完成后补充新请求 |
| case | 一组确定的输入长度、输出长度、负载和重复编号，例如 8Ki/1Ki、batch=2、第 1 次 |
| sweep | 扫描多组参数。input、output、batch/concurrency 中的取值组合分别运行，不是一起压测 |
| warmup | 正式测量前的准备请求。本工具 Native APC 专门发送输出长度为 1 的请求来建立前缀缓存 |
| replay | 再次发送 warmup 中的输入，尝试复用刚建立的缓存，不是回放网络抓包 |
| smoke test | 小规模试运行，用于确认部署、路由和结果能正常工作 |

### 1.3 benchmark 自己增加的组件

| 名词 | 为什么需要 |
|---|---|
| proxy | PD 分离的请求入口。客户端只访问它，由它选择 P/D 并完成对应 Connector 的 HTTP 握手；不等于 KV 数据必须经它转发 |
| LB / Load Balance | 负载均衡。内置 proxy 用自己观察到的在途请求数选择实例；不是按 NPU 利用率选择 |
| barrier / 屏障 | 暂时不让目标请求进入 Decode，等本轮各 D 的 KV 全部就绪后再统一放行 |
| coordinator | barrier 的协调服务，记录本轮目标请求、就绪状态和放行状态；只有 barrier 场景需要 |
| epoch | coordinator 中的一轮屏障实验。当前一次只运行一轮，避免混入另一轮请求 |
| KV Ready | 框架确认对应请求的 KV 已经可用；“请求已发送”或“某一层已收到”不等于整个请求 KV Ready |
| Scheduler | vLLM 调度器，决定每一步哪些请求进入计算。barrier 在这里控制放行并采集实际调度数据 |
| hook / observer | benchmark 安装的小入口及运行时观察代码，分别用于加载功能、记录方法调用和事件 |
| session | 一次部署的标识，由 `prepare` 保存。用于区分采集文件；不等于一次 case，重复 prepare 不会自动换 session |
| trace | 为分析耗时而记录的事件。它会增加开销，正式基线应先使用 off |

<a id="scenarios"></a>
## 2. 选择测试场景及理解实现原理

| 你要回答的问题 | `scenario` | 负载参数 | benchmark 附加服务 |
|---|---|---|---|
| 混部服务在前缀缓存已建立时，输出性能怎样？ | `native-apc` | `batch` | 无 |
| Mooncake PD 分离按业务流量运行时，整体性能怎样？ | `mooncake-lb` | `concurrency`、`requests` | proxy |
| KVAF PD 分离按业务流量运行时，整体性能怎样？ | `kvaf-lb` | `concurrency`、`requests` | proxy |
| Mooncake 在所有请求 KV 就绪后，集中 Decode 的性能怎样？ | `mooncake-barrier` | `batch` | proxy + coordinator |
| KVAF 在所有请求 KV 就绪后，集中 Decode 的性能怎样？ | `kvaf-barrier` | `batch` | proxy + coordinator |

### 2.1 Native APC：先缓存输入，再测输出

APC 是 Automatic Prefix Caching，即自动前缀缓存。benchmark 为不同请求准备独立输入，先在各 Rank 上发送输出 1 token 的 warmup，再把同样的输入发送到原 Rank，要求复用前缀缓存。不同请求使用不同 cache_salt，warmup 和对应 replay 使用相同 salt。

正式请求通过响应 usage 中的 cached_tokens 校验缓存命中。默认允许最多 512 个未缓存输入 token，不是要求绝对零 Prefill。缓存被驱逐、路由换到另一 Rank、服务未返回缓存信息，都可能导致验证失败。

此场景减小长输入 Prefill 对测量的影响，但**客户端并发发送不保证设备同时开始 Decode**。它不安装通用服务端调度采集器，因此没有实际 BS 或精确 Scheduler Decode TPS 时会显示 N/A。

### 2.2 Load Balance：持续补充请求，观察业务式负载

不做 APC warmup。benchmark 最多同时保持 `concurrency` 条请求，每完成一条就补充一条，直到发送完 `requests`。请求经历排队、Prefill、KV 交接和 Decode，客户端指标覆盖这些真实流程。

- **Mooncake LB**：proxy 分别选择 P 和 D；P 完成 Prefill 后，把原生 KV 传输描述交给 D。
- **KVAF LB**：P、D 分别选择在途请求最少的实例，P 的计数在 Prefill 返回时释放。先联系 D 建立接收关系，再走 P/D 原生回调握手，这就是代码中的 D-first。

LB 对 P 和 D 分别调度。proxy 只知道经过自身的流量，因此只启动一个 proxy worker，并避免混入绕过它的压测流量。

### 2.3 Barrier：KV 到齐后统一放行 Decode

benchmark 先检查 D 的容量是否允许目标 batch，然后向各 P/D 发送本轮请求。D 可以接收和准备 KV，但 Scheduler 暂时扣住目标 Decode 请求。所有目标请求就绪后，coordinator 发出放行信号，再测量 Decode 阶段。

这样可以减少“有的请求还在 Prefill、另一些已开始 Decode”造成的干扰。放行是控制层面的统一放行，**不是所有 NPU 在同一纳秒开始执行**。是否达到目标 BS，要看 Scheduler 的实际记录。

Mooncake 和 KVAF 共用屏障思路，但传输握手不同：KVAF 保留 D-first、实例 generation 校验，并额外检查 DDR 槽位和接收槽位。generation 是区分服务实例生命周期的标识，防止重启后误用旧实例的数据。

当前 barrier 要求 P/D DP 数相等，TP=PP=PCP=DCP=1；PCP/DCP 是 Prefill/Decode 上下文并行。**P 使用 TP8 的部署不能直接使用当前 barrier 适配。**

<a id="install"></a>
## 3. 安装 benchmark

### 3.1 哪台机器需要安装

| 位置 | 安装用途 |
|---|---|
| 测试客户端 | 发送请求、生成输入、生成报告；不需要 torch、NPU 驱动或 vLLM |
| proxy/coordinator 所在机器 | 启动 benchmark 附加服务，可以和测试客户端在一起 |
| P/D 的 vLLM Python 环境 | barrier 或 KVAF trace 加载 hook 时需要；必须装在实际启动 vLLM 的容器/虚拟环境里 |
| K 侧构建环境 | 仅安装主 KV 入库的 C++ 采集补丁时需要；随后使用原 KVAF 构建、部署流程 |

需要 Python 3.11 或以上。以下为本次可测试分支：

```bash
git clone -b codex/kv-trace-scenarios-guide https://github.com/x874808792/dsa-bench.git
cd dsa-bench
python3 -m pip install -e '.[services,data]'
dsa-bench --help
```

`services` 安装 proxy/coordinator 依赖；`data` 安装 tokenizer 依赖。只读 token-ID JSONL、且不在本机运行服务时，可以只执行 `python3 -m pip install -e .`。P/D 加载 hook 通常也只需要基础安装。

已有旧 `native-apc-pd-barrier` 包时，先停止相关服务，再卸载旧包，避免与本包同时提供 `pd_barrier`：

```bash
python3 -m pip uninstall native-apc-pd-barrier
python3 -m pip install -e .
python3 -c 'import dsa_bench,pd_barrier; print(dsa_bench.__file__); print(pd_barrier.__file__)'
```

最后一条命令打印的路径应指向本次安装目录。所有参与 hook 的 P/D 环境使用同一版本 benchmark。

**benchmark 不负责安装模型、搭建原生 KVAF/Mooncake、选择空闲卡或生成完整 vLLM serve 参数。** 先保留已经跑通的原生服务启动脚本，下文只给出接入 benchmark 需要增加的步骤。

<a id="patches"></a>
## 4. benchmark 会修改 vLLM 和 KVAF 的什么代码

这里的“插拔式”指：从 benchmark 安装补丁到现有源码，可以检查和卸载，**不要求切换 vLLM/KVAF 到专门的 benchmark 分支**。它不等于运行中的进程可以热加载、热卸载。

### 4.1 vLLM-Ascend 的基础入口和可选探针

| 文件 | 安装内容 | 实际效果 |
|---|---|---|
| `vllm_ascend/platform.py` | 在 `_setup_worker_and_scheduler` 插入配置入口 | barrier 时选择适配的 Scheduler；启用 Decode trace 时检查 eager 配置 |
| `vllm_ascend/distributed/kv_transfer/kvaf/pd/connector.py` | 在 `bind_pd_backend` 插入 observer 入口，仅 KVAF 安装 | 记录 P/D 事件、容量信息，并在需要时包装 KVAF 调用 |
| KVAF PD 下的 `sender.py`、`control.py`、`receiver.py`、`transfer.py` | `--kvaf-metadata` 安装控制调用和地址准备探针 | P 记录往返，D 记录处理、计划和 Pull 准备 |
| Mooncake connector | D 上使用 `--mooncake-trace` | 记录请求接收窗口和 READ 任务 |

没有直接修改 vLLM Core 源码；barrier 在运行时选择 benchmark 提供的 Scheduler 适配类。KVAF observer 包装现有方法，不替换整个 PDKVWorker。Decode trace 使用事件计时，不修改 Decode READ 算子实现。

安装命令在 P/D 实际使用的源码目录执行：

```bash
dsa-bench install --ascend-root /path/to/vllm-ascend --connector kvaf --check
dsa-bench install --ascend-root /path/to/vllm-ascend --connector kvaf
```

Mooncake barrier 改为 `--connector mooncake`，只接入 platform；D 必需。Native APC 和关闭 trace 的 Mooncake LB 可直接运行。KVAF LB 在 trace=off 时也可以使用原生服务。

`--check` 显示待修改内容而不写文件；安装会保存备份及 `.dsa-bench-install.json`。入口只有在启动环境设置 `DSA_BENCH_CONFIG` 时才加载。Python 源码安装后要重启 P/D。

### 4.2 KVAF：只补充 K 侧日志的关联标识

仅 `pd-main-store` 的 K 侧统计需要此补丁：

| 文件 | 修改 |
|---|---|
| `runtime/src/cpu_pull_urma.cc` | 原 `CPU_PULL_PROFILE` 日志增加 region_id、region_epoch、source_id、sequence |
| `runtime/src/remote_pull_service.cc` | READ 工作线程执行前设置当前任务关联上下文 |
| 新增 `runtime/src/cpu_pull_trace_context.h` | 保存线程独立的上下文，退出作用域时恢复 |

沿用 KVAF 已有的 build/post/CQ/total 计时，不改变传输协议、wire ABI 或 READ 算法。新增标识用于把 K 的日志对应到 D 的请求、层和片段。

```bash
dsa-bench install --kvaf-root /path/to/KVAF-Develop --check
dsa-bench install --kvaf-root /path/to/KVAF-Develop
```

安装器先在临时目录验证补丁，再写回这三个文件。重复执行不会重复打补丁；原文件内容保存在 `.dsa-bench-kvaf-install.json`，请保留。需要本机有 `git` 命令，但不要求特定分支名。

**安装后按原流程重新编译、部署并重启 K CPU 服务，运行的二进制才会包含新增日志。** 例如已有正确配置的 CPU 构建目录时可用 `cmake --build /path/to/existing-cpu-build -j8`；这不是从零配置 KVAF 的完整编译命令。

如果以前手动应用过 ZIP 内 KVAF 补丁，安装器不会擅自认领来源不明的修改。先核对并恢复这三个文件到补丁前状态，再交给安装器管理；不要覆盖你自己的其它修改。

<a id="config"></a>
## 5. 配置文件怎么填写

### 5.1 创建配置，不从空文件开始

```bash
dsa-bench init --scenario kvaf-barrier --config bench.yaml
```

把 `kvaf-barrier` 换成所选场景即可。生成的 IP、DP8 和模型路径只是示例，必须改成实际值。

建议每个场景使用独立目录，例如 `runs/native/bench.yaml`、`runs/kvaf-lb/bench.yaml`。本工具的 `.bench` 状态目录位于 YAML 所在目录；不要把多个独立部署的 YAML 放在同一个目录里共用状态。

下文示例假设 P=`141.62.38.12`、D=`141.62.38.24`，proxy/coordinator 在 D。地址仅为例子；可先用 P/D 各 DP2 跑通，再改 DP8/16。

### 5.2 分清“每 Rank 一个端口”和“单端口管理多个 Rank”

每 Rank 一个 API 端口：

```yaml
topology:
  prefill: {host: 141.62.38.12, port: 8300, dp: 2, tp: 1}
  decode: {host: 141.62.38.24, port: 8300, dp: 2, tp: 1}
```

表示 P/D 各有 `8300`、`8301` 两个接口。只修改 `dp: 2` 不会自动启动第二个 vLLM 服务。跨机器或端口不连续，填写实际地址列表：

```yaml
topology:
  decode:
    urls: [http://141.62.38.24:8300, http://141.62.38.12:8400]
    dp: 2
    tp: 1
```

Native APC 也支持单个 API 端口内部管理多个 DP Rank：

```yaml
topology:
  mixed:
    url: http://141.62.38.24:9000
    dp: 16
    tp: 1
    routing: header
```

这会发送 `X-data-parallel-rank`，要求你的服务版本确实支持按此 header 路由。HTTP 健康不证明路由正确；正式请求还要通过缓存命中验证。PD 分离当前要求每 Rank 独立端点。

### 5.3 输入与负载

APC/barrier：

```yaml
test:
  input: [8192, 16384]
  output: [1024]
  batch: [1, 2]
  repeat: 1
  timeout: 600
```

上述配置共运行 4 个 case。LB 用下面这段**替换** `test`，不能保留 `batch`：

```yaml
test:
  input: [8192]
  output: [1024]
  concurrency: [8, 16]
  requests: 256
  timeout: 600
```

`timeout` 单位是秒，作用于请求和测试阶段等整体时限，不是两个 token 之间的时限。128Ki 输入是 131072 tokens；服务的 max_model_len 要容纳输入、输出及相关实现余量。YAML 中声明容量不会改变 vLLM 启动参数。

### 5.4 合成输入和自己的数据集

默认 `data.source: synthetic`，需设置本地 `tokenizer` 路径。工具生成精确长度、不同前缀的 token-ID 输入；例如 DP8、batch 最大 32，需要 256 条输入。合成随机 token 用于控制长度，不代表真实语义或业务 MTP 接受率。

使用已有数据：

```yaml
data:
  source: jsonl
  path: prompts/128k.jsonl
  length_policy: exact
```

每行可以是 `{"prompt_token_ids": [123, 456, 789]}`，也可以是 `{"prompt": "输入文本"}`。上面的短数组只演示格式，实际长度必须匹配 `test.input`。文本需要 tokenizer，分词后直接发送 token IDs，不额外套聊天模板。

`exact` 要求长度相等；`truncate` 允许截短长输入，但不补齐短输入。当前还要求不同请求的首 token ID 不同，以保守地排除共享完整前缀 block。许多真实文本数据有相同开头，会被明确拒绝，不会被偷偷改写。

所有相对路径都相对 **bench.yaml 所在目录**。API 地址使用不带 `/v1` 的 base URL。服务端鉴权通过 `api_key_env` 指定的环境变量读取，默认 `OPENAI_API_KEY`。

<a id="native"></a>
## 6. 部署和测试：PD 混部 Native APC

**适用：已经能正常推理的混部服务，希望尽量排除长输入 Prefill 干扰。**

1. 按原脚本启动混部 vLLM，启用 `--enable-prefix-caching --enable-prompt-tokens-details`。确保服务支持缓存 token 信息，以及所选的 Rank 路由方式。
2. 在测试客户端创建、修改配置：

```bash
mkdir -p runs/native
dsa-bench init --scenario native-apc --config runs/native/bench.yaml
# 编辑 model、tokenizer、topology.mixed，确认 DP、TP 和端口
```

<a id="native-fixed"></a>
下面是一份定长配置。示例服务的两个 Rank 分别监听 8090、8091。如果混部服务只暴露一个可按 Rank 路由的端口，按第 5.2 节填写 `url` 和 `routing: header`。

```yaml
version: 1
scenario: native-apc
model: glm
tokenizer: /home/models/glm5-mtp-4l
topology:
  mixed: {host: 141.62.38.24, port: 8090, dp: 2, tp: 1}
data: {source: synthetic}
test:
  input: [8192]
  output: [128]
  batch: [1]
trace: {mode: 'off'}
```

3. 不需要 benchmark proxy/coordinator，不需要安装 barrier hook。依次运行：

```bash
dsa-bench doctor --config runs/native/bench.yaml
dsa-bench run --config runs/native/bench.yaml --input 8192 --output 128 --batch 1
# 小测试通过后再扫描
dsa-bench run --config runs/native/bench.yaml --input 8192,16384 --output 1024 --batch 1,2,4 --repeat 3
```

4. 查看 case 是否通过 APC 命中校验，再看客户端 TPOT/TPS/MTP。`cached_tokens` 缺失或不足时，这轮不能作为有效 APC 性能；即使有输出，也不要只看延迟数字。

双机 DP16、128Ki/1Ki 的示例：先把 mixed 配成实际 DP16 路由并调整服务容量，再执行：

```bash
dsa-bench run --config runs/native/bench.yaml --input 131072 --output 1024 --batch 16,32
```

这对应总请求数 256/512，长输入需要较多客户端 RAM、结果磁盘和服务缓存空间。若 warmup 建立的前缀被驱逐，增加 timeout 不能解决缓存容量问题。

<a id="native-varlen"></a>
### 混部变长输入与变长输出

变长 Native APC 支持原版逻辑 token 预算和 [KVAF HBM 预算](examples/kvaf-varlen.yaml)。以下先介绍原版和共用路由配置。复制 [变长配置](examples/native-apc-varlen.yaml)，设置统一的内部 DP 服务入口、实际 DP、模型长度、数据集路径和 `test.rank_token_budget`。移除旧配置的 `test.batch`、`data.rank_assignment`。原版 vLLM-Ascend 和 KVAF 混部使用同一个 vLLM Core 路由挂钩。预算示例 100 万 tokens，实际取值需按部署容量确定。

多 Rank 在线选样时，在客户端和每个 vLLM API 环境更新到同一版本。在 vLLM API 容器的仓库根目录执行以下命令。原版和 KVAF 都要定位到实际导入的 vLLM Core，挂钩适配 `ced6857afa` 的内部 DP 评分循环。已有同版本路由补丁可以重复执行安装命令。

```bash
python -m pip install -e . --no-deps
VLLM_ROOT=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).resolve().parents[1])')
python -m dsa_bench.budget_route --vllm-root "$VLLM_ROOT"
```

在 `vllm serve` 启动参数中增加下面这一项，重启所有 API 进程。旧的 `DSA_BENCH_ROUTE_DIR` 和共享目录挂载可移除。仅回放已有 Plan 或 DP1 无需安装这套路由组件。

```bash
--middleware dsa_bench.budget_route.BudgetRouteMiddleware
```

请直连内部 DP 的统一 API 入口。服务端需要在同一个 API 进程执行中间件和路由选择。用专用测试入口，避免代理缓冲或过滤请求头。Warmup 通过 `X-DSA-Allowed-Ranks` 传候选集合，服务端按 `X-Request-Id` 关联，选定 Rank 后立即通过 `X-DSA-Selected-Rank` 响应头确认。缺少确认、Rank 越界或 Warmup 失败都将中止选样。正式回放沿用原有指定 Rank 的请求头。

在客户端直接运行。输入支持 JSONL 中的 `prompt_token_ids`、整数数组 `question` 或配置的文本字段。seed 打乱样本顺序并为每条样本抽取正式输出长度。对符合模型上下文限制的请求，warmup 使用原始输入、生成 1 token，按「原输入长度 + 正式目标输出长度」累计预留。客户端逐条等待路由确认，服务端仅在仍具备余额的 Rank 中执行自身评分，已获分配的 warmup 可并行运行。该机制要求一次 case 独占预算，另一个独立 case 或业务流量的占用不计入本轮。单 Rank 服务无需路由挂钩。

```bash
cp examples/native-apc-varlen.yaml bench-varlen.yaml
dsa-bench run --config bench-varlen.yaml --dataset-seed 1024 --verbose
# 另一套服务使用同一份 plan（CFG 指向另一服务）
dsa-bench run --config "$CFG" --replay-plan "$PLAN" --verbose
# 只做在线 warmup、记录分配并保存计划
dsa-bench plan --config bench-varlen.yaml --out plans/budget-1024.jsonl
```

原版 Token 模式下，首个无法放入任何 Rank 的合格请求会终止选样，保留剩余预算；也可能先耗尽数据集。使用 `--verbose` 查看每个 Rank 输入长度的 min/median/max，JSON 报告也保留这些值。plan 记录停止原因、各 Rank 请求条数与预留总量。所有 warmup 成功后写出 v2 plan，再按相同 rank 和 salt 一次并发提交正式请求。回放在目标部署重新预热，使用该轮的新 salt；无需原数据集。旧版等 BS 的 v1 变长 plan 不适用于此场景。固定长度 Native APC 继续使用每 Rank BS。

沿用每条请求的 APC `max_uncached` 校验。汇总的平均输入和实际输出长度为所有 Rank 正式成功请求的 usage 总和分别除以成功请求数。客户端集中放行后由 vLLM Scheduler 决定实际 batch；客户端窗口吞吐反映输出到达情况。抢占观测取配置的 metrics 端点在正式轮的计数增量，含同时段其他流量，计数缺失显示 N/A；抢占不影响通过条件。逻辑预算不等价于物理 HBM 占用。卸载时删除启动参数中的 BudgetRouteMiddleware，运行 `python -m dsa_bench.budget_route --vllm-root /vllm-workspace/vllm --restore` 后重启 API。

#### KVAF 变长序列按 HBM 容量选样

适用于 GLM 的 PD 混部、TP1、PP1。原版继续用 `test.rank_token_budget`。KVAF 使用 `test.kvaf_budget`，两者必须二选一。定长测试不变。选样沿用上面的内部 DP 路由挂钩和 HTTP 中间件，不需要共享目录。仅更新预算算法时，已经部署 HTTP 路由版的服务可继续使用。首次部署先按上节安装挂钩，在 vLLM 命令加入 `--middleware dsa_bench.budget_route.BudgetRouteMiddleware` 并重启 API。KVAF 卸载和 APC 需在服务端单独启用。

1. 在仓库根目录安装客户端，复制 [DP16 配置示例](examples/kvaf-varlen.yaml)。使用本地 JSONL 数据集，路径相对于配置文件。
2. 将服务地址、模型名、DP、上下文限制、KV 参数和数据路径改为实值。示例中的 10 GiB、32768 和 4096 只用于演示。客户端不会探测设备内存或修改服务端阈值。
3. 从保守的预算开始运行。检查各 Rank 的请求数、估算 HBM、服务端峰值、APC、抢占和 SSE 窗口。逐档提高 utilization 时重新选样，固定 Plan 只会重放同一批请求。

```bash
python -m pip install -e .
cp examples/kvaf-varlen.yaml bench-kvaf-varlen.yaml
# 先编辑 bench-kvaf-varlen.yaml，再运行
dsa-bench run --config bench-kvaf-varlen.yaml --dataset-seed 1024 --verbose
```

按原始输入长度 I 判断卸载。令 O 为本条正式目标输出长度，Warmup 只生成 1 token 也按 O 预留。align 将长度向上取整到 block_size 的倍数。

```text
L = align(I + O + lookahead_tokens)
M = L                                  当 I <= kvaf_resident_kv
M = align(kvaf_hot_kv + extra_hot_tokens) 当 I > kvaf_resident_kv
HBM bytes = 132 × 21 × L + 788 × L + 656 × 78 × M
每卡预算 bytes = floor(available_kv_gib × 2^30 × utilization)
```

| test.kvaf_budget 参数 | 配置说明 |
|---|---|
| available_kv_gib | 必填。三类 KV 实际可用的 HBM 总空间，单位 GiB。统一数值或按 Rank 0 到 DP−1 依次填写，例如 DP4 可填 [10, 9.8, 10, 9.5]。不要填整卡容量、DDR 池或虚拟 KV 容量 |
| kvaf_resident_kv / kvaf_hot_kv | 必填。与服务端的驻留阈值和 Hot KV 长度一致，单位 token |
| utilization | 取值 (0, 1]，省略时 0.9，示例从 0.8 开始 |
| block_size / extra_hot_tokens | 默认各 128。前者是对齐粒度，后者是卸载请求的额外主 KV 长度 |
| lookahead_tokens | 默认 0。按实际分配配置额外前瞻长度，避免重复预留 |
| fill_policy | 默认 skip_no_fit，放不下就跳过并继续扫描。first_no_fit 遇到第一条无处放置的合格请求就停止 |

请求按 seed 顺序到达，服务端仅在剩余字节数足够的 Rank 中评分，确认后扣账。整个测试批次不回收预留。跳过请求可能改变长度分布，也不能保证全局最大 BS。比较 `scanned_lengths`（已扫描，含上下文超限样本）和 `kvaf_summary.selected_lengths`（入选），区间左闭右开，512K 计入最后一档，另列范围外样本。first_no_fit 只统计扫描到的前缀。

**容量边界** 这套估算假定三类 KV 共用容量，使用上述固定系数和统一对齐粒度。它不校验独立缓存池、共享 DDR 容量、并发 Prefill 临时峰值或其他流量。请单独核对这些限制及 max-num-seqs。计划请求数超过执行槽位时可能排队，SSE 共同窗口也可能不存在。预算不能保证零 OOM 或零抢占。

**生成和回放** 直接 run 已自动保存 Plan。也可以单独执行在线 Warmup，输出路径须尚不存在。

```bash
mkdir -p plans
dsa-bench plan --config bench-kvaf-varlen.yaml --dataset-seed 1024 --out plans/kvaf-1024.jsonl
dsa-bench run --config bench-kvaf-varlen.yaml --replay-plan plans/kvaf-1024.jsonl --verbose
```

KVAF 新建 v3 Plan，逐请求的 kvaf 字段记录三类字节数和卸载标志，reserved_tokens_by_rank 仍然表示逻辑长度。KVAF 也能回放原版 v2 Plan。回放先验原始哈希、模型、拓扑、输出范围和源预留，再按目标 YAML 重新估算，超限则在预热前拒绝，不改 Rank 或删请求。原版 Token 模式继续接收匹配预算的 v2 Plan。对比时查看 summary.json 顶层 kvaf_summary（目标估算），plan 内的统计和哈希保留来源值。每 Rank 明细见 ranks，总量见 total，CSV 汇总字段以 kvaf_estimated_ 开头。



#### KVAF 混部逐池准入（GLM，TP1/PP1，128-token 页）

先从本次服务启动的两个节点各取一份包含完整 `KVAF cache layout` 的 worker 日志，在 benchmark 容器汇总。按实际启动参数填写 resident 阈值和 speculative token 数。这两项没有包含在容量表中。使用同一次部署的日志，服务重新启动后重新导入。导入器按文件、worker PID 和全局 Rank 归组，拒绝缺失或重复 Rank。日志本身没有跨机启动标识，需自行确认批次。

```bash
python -m dsa_bench.kvaf_pools --logs node0/output node1/output \
  --dp 16 --resident-threshold 65536 --lookahead-tokens 3 --out layouts/dp16.json
```

沿用变长 YAML，将整个 `test.kvaf_budget` 替换如下，并把 `test.max_model_len` 设置为服务支持值（本例 524288）。文件路径相对 YAML。每个 Rank 的实际容量、offload 页数及 max_num_seqs 来自日志。

```yaml
test:
  kvaf_budget:
    pool_file: layouts/dp16.json
    fill_policy: skip_no_fit
  output_range: {min: 1024, max: 1024}
  max_model_len: 524288
  timeout: 3600
  repeat: 1
```

对每条请求计算 L＝输入＋该阶段输出上限，H＝向上取整((L＋speculative tokens)/128)。Index/MTP 预留 H 块，DDR 保守预留 H＋2 页，Target HBM 在 L 不超过 resident 阈值时预留 H 页，否则取该 Rank 的 offload 页数。每条占一个并发槽。warmup 按输出 1 独立合计，正式轮按目标输出合计；B 共享前缀回放只核对各 Rank 最长的一条 warmup。所有池都容纳得下的 Rank 才进入原有路由选择。skip_no_fit 跳过两轮无法容纳的请求继续按原随机顺序选样；first_no_fit 在第一次无法容纳时停止。

```bash
mkdir -p plans
dsa-bench plan --config bench-kvaf-varlen.yaml --dataset-seed 1024 --out plans/pools-A.jsonl
dsa-bench run --config bench-kvaf-varlen.yaml --replay-plan plans/pools-A.jsonl --verbose
# 同一组合测共享前缀 B
dsa-bench run --config bench-kvaf-varlen.yaml --replay-plan plans/pools-A.jsonl \
  --replay-dataset token_datasets/B_shared_prefix.native.jsonl --verbose
```

直接 run 也会在线生成 v4 Plan。已有 v2/v3 Plan 可以在新 YAML 下回放；客户端先按当前布局重算，超限会报告 Rank、阶段、池及需求/容量。要重新选择请求组合，使用 plan 或直接 run。查看 summary.json 的 pool_summary：每 Rank 的 capacity、warmup 和 decode 分别给出容量和两阶段计划预留。请求数是计划并发，逐池校验通过后仍需检查 APC 命中、抢占和共同输出窗口。

#### 用 A 的变长 Plan 测 B 的共享前缀（PD 混部）

A 和 B 的非空 JSONL 行须一一对应。每条入选请求在 A、B 中的实际 token 数须一致，且同一 Rank 的所有 B 请求都须是该 Rank 最长 B 请求的 token 前缀。B 可以有自己的 sample_id。报告沿用 A 的 sample_id 方便逐请求对照。

沿用 A 的 YAML、预算和拓扑。旧 v2/v3 Plan 首次转换需要 YAML 的 `data.path` 指向原始 A，客户端据此核对输入并恢复数据集行号。新版 Plan 已保存行号。首次测试：

```bash
dsa-bench run --config bench-kvaf-varlen.yaml --replay-plan plans/kvaf-1024.jsonl \
  --replay-dataset token_datasets/B_shared_prefix.native.jsonl --verbose
```

客户端逐行换成 B 的输入，保留 Rank、顺序及目标输出长度。每个有请求的 Rank 仅发送本 Rank 最长的 B 输入做一次单输出 token 的预热，同一轮同一 Rank 的正式请求与预热共享 cache_salt。所有预热完成后并发回放 B。此功能只需更新 benchmark 客户端。

结果目录的 `plan.jsonl` 是完整 B Plan。再次测试时将它传给 `--replay-plan` 即可，无需 A 或 B 数据集文件。检查同目录的 `summary.json`：

- `plan.source_plan_hash` 对应 A 的哈希，`plan.plan_hash` 对应 B 的哈希。
- `warmup_stats` 给出预热请求数、输入 token 总数和耗时（秒）。请求数应等于有正式请求的 Rank 数。
- `apc.verified` 应为 true，`ranks[].uncached_max` 应在 YAML 的 `apc.max_uncached` 内。性能数据对应 B 的共享前缀负载。

<a id="lb"></a>
## 7. 部署和测试：PD 分离 Load Balance

### 7.1 创建配置和附加服务

以下以 KVAF LB 为例，Mooncake 换场景名即可：

```bash
mkdir -p runs/kvaf-lb
dsa-bench init --scenario kvaf-lb --config runs/kvaf-lb/bench.yaml
# 编辑 model/tokenizer、P/D 实际端口、proxy.url、concurrency/requests
dsa-bench prepare --config runs/kvaf-lb/bench.yaml
dsa-bench services start --config runs/kvaf-lb/bench.yaml
dsa-bench services status --config runs/kvaf-lb/bench.yaml
```

在 `proxy.url` 对应机器上启动服务。默认监听 `0.0.0.0`，url 填其它节点能访问的地址，不能把跨机器回调地址写成 127.0.0.1。

LB 只启动 proxy，不启动 barrier coordinator。关闭 trace 的 Mooncake LB 无需框架补丁；KVAF LB 的 `trace.mode: off` 也无需 observer。**开启 KVAF trace 时，再执行第 9 节的 hook、环境变量和同步步骤。**

<a id="lb-configs"></a>
下面两份 YAML 分别保存到各自运行目录的 `bench.yaml`。初次部署先测推理。要开 trace，先修改 YAML 的 `trace`，再做 prepare 和服务部署。

**KVAF LB**。每个 P 的 KVAF 连接配置要能找到全部候选 D。proxy 先联系 D 建立接收关系，再由 P 完成 Prefill。

```yaml
version: 1
scenario: kvaf-lb
model: glm
tokenizer: /home/models/glm5-mtp-4l
topology:
  prefill: {host: 141.62.38.12, port: 8090, dp: 2, tp: 1}
  decode: {host: 141.62.38.24, port: 8090, dp: 2, tp: 1}
proxy: {url: http://141.62.38.24:1999}
data: {source: synthetic}
test:
  input: [8192]
  output: [128]
  concurrency: [2]
  requests: 2
trace: {mode: 'off'}
```

**Mooncake LB**。先由 P 做 Prefill，proxy 再把传输描述随请求交给 D。沿用自己的 Mooncake 服务启动参数。以下配置放在 `runs/mooncake-lb/bench.yaml`。

```yaml
version: 1
scenario: mooncake-lb
model: glm
tokenizer: /home/models/glm5-mtp-4l
topology:
  prefill: {host: 141.62.38.12, port: 8090, dp: 2, tp: 1}
  decode: {host: 141.62.38.24, port: 8090, dp: 2, tp: 1}
proxy: {url: http://141.62.38.24:1999}
data: {source: synthetic}
test:
  input: [8192]
  output: [128]
  concurrency: [2]
  requests: 2
trace: {mode: 'off'}
```

```bash
CFG=runs/mooncake-lb/bench.yaml
dsa-bench prepare --config "$CFG"
dsa-bench services start --config "$CFG"
# P、D 就绪后执行
dsa-bench doctor --config "$CFG"
dsa-bench run --config "$CFG" --concurrency 2 --requests 2 --verbose
```

示例中两套部署共用 proxy 端口 1999。切换实验时先用原配置执行 `dsa-bench services stop --config "$CFG"`，或为新实验分配空闲端口。

### 7.2 启动原生 P/D 服务

保留原生 Connector 配置：Mooncake 使用 `MooncakeConnectorV1`，KVAF 使用 `PDKVoffloadConnector`。使用原有启动脚本、KVAF CPU/初始化服务和端口规划。确保 P/D API 地址与 YAML 完全对应。

Barrier 需要等量 P/D。LB 独立选择 P、D，KVAF 的每个 P 都需要配置可到达全部候选 D 的 decode_endpoints。

如果之前已装 hook 且导出了 `DSA_BENCH_CONFIG`，要同步为当前 LB 的配置和 deployment.json，重启 P/D；LB 配置会跳过 barrier Scheduler。不要让进程继续读取旧 barrier 配置。

### 7.3 测试

```bash
dsa-bench doctor --config runs/kvaf-lb/bench.yaml
# 单波小测试：最多 2 条在途，总共 2 条
dsa-bench run --config runs/kvaf-lb/bench.yaml --input 8192 --output 128 --concurrency 2 --requests 2
# 持续补充请求，观察吞吐和尾延迟
dsa-bench run --config runs/kvaf-lb/bench.yaml --concurrency 8,16,32 --requests 256 --verbose
```

Mooncake 对应 `mooncake-lb` 配置，测试命令相同。LB 优先查看成功率、E2E、TTFT、客户端输出 TPS 和 MTP；客户端并发不能当作实际设备 BS。

内置 proxy 面向 `/v1/completions`、流式输出、token-ID prompt、n=1。KVAF 还使用 `/v1/metaserver` 回调。不能仅因为外部 proxy 有 completions 接口就替换它；还需满足本工具的 `/pd/routing` 和 Connector 握手约定。

<a id="barrier"></a>
## 8. 部署和测试：PD 分离 Barrier

### 8.1 先确认条件

P/D 数量相等，当前适配的 TP/PP/PCP/DCP 均为 1；使用独占测试实例。模型、max_model_len、max_num_seqs、KVAF DDR/接收容量都应支持所选负载。

以下以 P/D 各 DP2、KVAF barrier 为例。确认成功后将实际部署和 YAML 一起扩展到 DP8/16。Mooncake 使用相同操作流程，但修改场景与 connector 参数。

### 8.2 在 D（本例的控制机）准备配置

```bash
mkdir -p runs/kvaf-barrier
dsa-bench init --scenario kvaf-barrier --config runs/kvaf-barrier/bench.yaml
```

将生成的配置改成实际值，例如：

```yaml
version: 1
scenario: kvaf-barrier
model: glm
tokenizer: /home/models/glm5-mtp-4l
topology:
  prefill: {host: 141.62.38.12, port: 8300, dp: 2, tp: 1}
  decode: {host: 141.62.38.24, port: 8300, dp: 2, tp: 1}
proxy:
  url: http://141.62.38.24:1999
barrier:
  url: http://141.62.38.24:1998
data:
  source: synthetic
test:
  input: [8192]
  output: [128]
  batch: [1]
trace:
  mode: off
```

```bash
dsa-bench prepare --config runs/kvaf-barrier/bench.yaml
```

`prepare` 生成 `.bench/deployment.json`（配置标识）、`.bench/barrier.token`（协调服务凭据）、`.bench/k-trace.env`（K 采集环境）。它不启动 vLLM，也不改变已有 token/session。

**Mooncake Barrier** 使用下面的配置。保存到 `runs/mooncake-barrier/bench.yaml` 后，执行本节相同的 prepare、同步和启动步骤，D 的框架补丁选择 `--connector mooncake`。

```yaml
version: 1
scenario: mooncake-barrier
model: glm
tokenizer: /home/models/glm5-mtp-4l
topology:
  prefill: {host: 141.62.38.12, port: 8090, dp: 2, tp: 1}
  decode: {host: 141.62.38.24, port: 8090, dp: 2, tp: 1}
proxy: {url: http://141.62.38.24:1999}
barrier: {url: http://141.62.38.24:1998}
data: {source: synthetic}
test:
  input: [8192]
  output: [128]
  batch: [1]
trace: {mode: 'off'}
```

服务就绪后运行：

```bash
CFG=runs/mooncake-barrier/bench.yaml
dsa-bench doctor --config "$CFG"
dsa-bench run --config "$CFG" --input 8192 --output 128 --batch 1 --verbose
```

### 8.3 同步到 P/D，并安装 hook

假设 benchmark 在各机器的 `/home/local_kiwi/dsa-bench`，本例在 D 执行：

```bash
ssh root@141.62.38.12 'mkdir -p /home/local_kiwi/dsa-bench/runs/kvaf-barrier/.bench'
scp runs/kvaf-barrier/bench.yaml root@141.62.38.12:/home/local_kiwi/dsa-bench/runs/kvaf-barrier/
scp runs/kvaf-barrier/.bench/deployment.json runs/kvaf-barrier/.bench/barrier.token \
  root@141.62.38.12:/home/local_kiwi/dsa-bench/runs/kvaf-barrier/.bench/
```

P/D 使用同一份文件，不要在 P 上重新生成另一套 token。若还有独立客户端，也同步相同配置与凭据。使用相同绝对目录最简单，尤其配置里还有相对路径时。

KVAF 在 P/D 的实际 vLLM Python 环境执行第 4 节安装命令。Mooncake 改 `--connector mooncake`，D 必需。随后在原启动脚本中、vLLM 启动命令之前加入：

```bash
export DSA_BENCH_CONFIG=/home/local_kiwi/dsa-bench/runs/kvaf-barrier/bench.yaml
unset A5_BENCH_KVAF_CONFIG
```

保留原生模型和 Connector 参数。每 Rank API 端口必须与 YAML 对应；如果 launcher 用参数传入 port/rank，就检查传入结果，而不是只检查脚本默认值。

KVAF 的 `kv_port` 使用原生基址，目标分支自行按 DP/TP 计算端口；不要因为 API 端口已经按 Rank 增加，又给 kv_port 重复加一次 Rank。P 的 decode_endpoints、D 的 cpu_addresses、原生初始化服务仍按 KVAF 原部署维护。

### 8.4 启动并试跑

启动顺序：KVAF 原生 CPU/初始化服务（Mooncake 使用自己的原生依赖）→ benchmark services → P/D 服务。

```bash
# 本例在 D 执行，启动 proxy 和 coordinator
dsa-bench services start --config runs/kvaf-barrier/bench.yaml
dsa-bench services status --config runs/kvaf-barrier/bench.yaml
# 此时用你原有脚本启动 P/D，然后执行：
dsa-bench doctor --config runs/kvaf-barrier/bench.yaml
dsa-bench run --config runs/kvaf-barrier/bench.yaml --input 8192 --output 128 --batch 1 --verbose
```

小测试通过后：

```bash
dsa-bench run --config runs/kvaf-barrier/bench.yaml --input 8192,16384 --output 1024 --batch 1,2,4 --repeat 3
```

Mooncake barrier 使用 `mooncake-barrier` 配置，测试步骤相同。检查放行/完成状态、各 Rank 遥测和实际 BS 是否达标，再比较 Decode 指标。

容量不够时，本工具在发送 Prefill 前记录 `SKIPPED_CAPACITY`，不会偷偷降小 batch。其它失败通常停止后续 case；异常后确认 D 已清理本轮请求，再继续。服务日志见配置旁的 `.bench/proxy.log`、`.bench/coordinator.log`，协调事件见 `.bench/coordinator.jsonl`。

<a id="trace"></a>
## 9. 开启、收集和分析 KV trace

### 9.1 选择观察路径

KV trace 支持 `kvaf-lb`、`kvaf-barrier` 和 `mooncake-lb`。先把对应推理场景在 off 下跑通。

| `trace.mode` | 观察什么 | 额外要求 |
|---|---|---|
| `off` | 不采集 KV trace | barrier 自身调度/容量事件仍保留 |
| `pd-main-store` | P HBM → K DDR 主 KV 入库 | P/D hook；K 补丁、重编译及 profile 环境 |
| `pd-npu-receive` | P HBM → D HBM 接收 | P/D hook；固定使用 SDK profile |
| `decode-main-read` | Decode 主 KV 从 DDR 回读 | P/D hook；P/D 启动参数加 `--enforce-eager` |

可同时开启：

```yaml
trace:
  mode: [pd-main-store, pd-npu-receive, decode-main-read]
  directory: /home/local_kiwi/kvaf_trace
  paths: []
```

也可以写单个字符串，例如 `mode: pd-main-store`。off 不能与其它项组合；旧 `host/sdk` 取值已取消。

**Decode trace 当前只支持 eager 诊断，不能采集图回放。** 图回放不逐次经过 Python 包装器，不能把图捕获时的一次事件冒充每一步 Decode；本版会明确拒绝图模式。启用场景 3 会改变运行方式，因此不能把这轮 TPOT 当作图模式正式性能。

Mooncake LB 单独使用 `trace.mode: mooncake-receive`。安装位置、采集步骤见第 11 节的 Mooncake 小节。Native APC（含变长）和 Mooncake Barrier 使用 `off`。

### 9.2 KVAF 安装并重启

1. P/D 都安装本版本 benchmark 和第 4 节的 vLLM hook。要看 P/D 元数据往返和 D 侧地址准备，在预检和安装两条命令中都加 `--kvaf-metadata`。用 vLLM 的启动 Python 执行以下命令可以定位源码，避免把插件启动日志混入路径。

   ```bash
   ASCEND_SRC=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm_ascend").origin).resolve().parents[1])')
   dsa-bench install --ascend-root "$ASCEND_SRC" --connector kvaf --kvaf-metadata --check
   dsa-bench install --ascend-root "$ASCEND_SRC" --connector kvaf --kvaf-metadata
   ```

2. 包含 `pd-main-store` 时，在 K 构建环境安装 KVAF 补丁，重新编译、部署。
3. 修改 YAML 后执行 `prepare`，同步 YAML 与 `.bench/deployment.json` 到 P/D；barrier 还需相同 token。
4. P/D 启动 shell 导出 `DSA_BENCH_CONFIG`；包含场景 3 时加入 `--enforce-eager`，重启 P/D。
5. 将生成的 `.bench/k-trace.env` 复制到每个 K 节点，在启动 CPU 服务的同一 shell 中执行：

```bash
source /path/to/k-trace.env
# 然后运行原 K CPU 服务启动命令，将 stdout/stderr 保存到本节点独立的 .log 文件
```

入库场景会设置 `KVAF_CPU_PULL_PROFILE=1`、`KVAF_CPU_PULL_PROFILE_EACH=1`、`KVAF_CPU_PULL_PROFILE_WARMUP=0`；其它模式设置 PROFILE=0。重新配置只影响之后启动的进程，不会修改已运行 K 服务的环境。

### 9.3 跑测试并收集文件

测试命令与原场景相同。建议依次测 off、单独场景 1、单独场景 2、单独场景 3、三者组合，每次修改采集配置后重新 prepare、同步并重启。

P/D JSONL 位于 `trace.directory/<session_id>/`；session_id 可在 deployment.json 查看。K 数据在 CPU 服务 stderr 日志中。把对应实验文件收集到客户端，按节点分目录，避免覆盖同名文件：

下面以 KVAF LB 为例，在 D 节点汇总刚结束的 case。先把 `RESULT` 设成 run 回显的那条 `summary.json` 的绝对路径。`CFG` 使用这轮的配置，`TRACE_ROOT` 改为配置里的 `trace.directory`。示例假设 P、D 的目录结构相同，SSH 能看到服务容器写出的文件。

```bash
CASE_DIR=$(dirname "${RESULT:?请先设置本轮 summary.json 路径}")
COLLECT="$CASE_DIR/collected"
SESSION=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["session_id"])' \
  "$(dirname "$CFG")/.bench/deployment.json")
TRACE_ROOT=/home/local_kiwi/kvaf_trace/lb-dp2
mkdir -p "$COLLECT"/{P,D,K0,K1}
cp "$TRACE_ROOT/$SESSION"/D-*.jsonl "$COLLECT/D/"
rsync -av --include='P-*.jsonl' --exclude='*' \
  "root@141.62.38.12:$TRACE_ROOT/$SESSION/" "$COLLECT/P/"

# 将主机名、日志路径替换为本轮真正启动的 K 服务和日志
scp root@K_HOST_0:/path/to/kserver_27997.log "$COLLECT/K0/"
scp root@K_HOST_1:/path/to/kserver_27997.log "$COLLECT/K1/"

dsa-bench report "$RESULT" --trace-path "$COLLECT" --verbose
dsa-bench report "$RESULT" --trace-path "$COLLECT" --json > "$CASE_DIR/report-with-trace.json"
```

多 K 服务分别收集。分析历史实验时，先从该 case 对应的 D trace 确认 session，避免读到后来重新部署的文件。报告中查看 P/D Rank 覆盖、K 的未关联数和 D/K 入库字节数。`report` 只重新汇总日志，保存的新 JSON 可以和运行时的原始 summary 对照。

### 9.4 实际如何采集

- **入库**：D 侧记录外层协调、异步提交与完成；K 侧使用原有 URMA READ profile。用 region_id、region_epoch、source_id、sequence、mr_id 关联，再核对字节数。
- **NPU 接收**：observer 调用 SDK 的 profile 功能，保存 Host 各步骤和设备事件时间。这里取消的是用户选择的 host 模式，不是取消 Host 时间指标。
- **Decode 回读**：在 batch_get 前后记录 NPU stream event，再异步复制 miss_count 到固定页 CPU 内存；后续检查完成后读取耗时。按 miss_count×单 token 输出字节数计算实际远端载荷，不把 HBM 命中算成 DDR 流量。

Decode 每条样本属于一层的整个 Get batch，request_ids 是相关请求集合，不能把整批时间分别算给每条请求。仅采集纯 Decode 路径；Prefill、初始化 Get、MTP local_layer 重用不计入。事件和异步复制仍有开销，请在相同 eager 配置下比较 off/on。

<a id="metrics"></a>
## 10. 推理性能指标：含义、采集和比较方法

### 10.1 先区分三个数据来源

**客户端 SSE**：客户端给请求打时间戳，并记录流式输出。SSE 是服务逐段发送结果的方式，一段可能有多个 token，不能把“一个网络包”当作“一个 token”。

**Scheduler**：barrier 适配在 vLLM 调度输出中记录每请求实际提交的 token 增量、批大小及 MTP 数据，能观察服务端 Decode。Native APC/LB 当前没有同样的通用采集器。

**Prometheus**：读取服务 `/metrics` 暴露的累计计数，在实验前后相减。用于 APC/LB 的 MTP 等观察；同一 exporter 上的其它业务也会进入差分。

### 10.2 指标定义

| 指标 | 怎么计算 | 怎么理解 |
|---|---|---|
| 成功/失败请求数 | 按请求完成和校验状态计数 | 比较性能前先确认失败率；不应只取少数成功请求宣称吞吐提高 |
| E2E，端到端时延 | 客户端发送到 SSE 流结束 | 包含排队、Prefill、传输、Decode；barrier 还包含人为等待 |
| TTFT，首输出时延 | 发送到首个实际输出；忽略角色和空事件 | 实际输出可为 text、reasoning 或有效 token IDs，不一定是用户可见正文 |
| TPOT / client | 每请求 `(最后非空输出时刻−首个输出时刻)/(completion_tokens−1)` | 每请求的平均输出间隔；输出不足 2 token 时 N/A |
| TPOT / SSE 窗口 | 相邻输出事件时间差 / 本次新增 token 数 | 只有完整真实 token-ID 计数时才提供；受网络和输出合并影响 |
| TPOT / Scheduler | 相邻调度输出观测时间差 / 对应请求新增 committed token 数 | barrier 服务端归一化输出间隔；MTP 多 token 会折算，不是逐 token 硬件发射时间 |
| TPS / E2E 输出 | 成功输出 token 总数 / 最早发送到最晚结束的时长 | 整体吞吐；观察时长包括失败请求占据的时间 |
| TPS / 客户端输出窗口 | 裁剪窗口中完整事件间隔的新增 token 数 / 窗口时长 | 仍可能包含排队、Prefill 干扰，不等于服务端纯 Decode TPS |
| TPS / Decode 窗口 | 公共窗口中 Scheduler 记录的 token 总数 / 窗口时长 | barrier；需完整 Rank 遥测与已验证的共同主机时钟域，否则不伪造跨机总 TPS |
| MTP 接受率 / Scheduler | 有效 accepted draft tokens / 有效 draft tokens | barrier 窗口内计数，排除 grammar-invalid draft，不把 bonus token 算作 accepted draft |
| MTP 接受率 / Prometheus | 测量后减测量前的 accepted / draft counters | APC/LB；排除 APC warmup，但不排除相同 exporter 上其它流量 |
| 实际 BS | Scheduler 记录每步批大小、分布、达到目标步的比例 | 用来判断目标 batch 是否实现；没有服务端数据时 N/A |

MTP 是一次提出多个候选 token、由模型验证接受的机制。接受率高通常意味着候选更有效，但随机合成输入的接受率不能代表真实业务。

### 10.3 p50、p95、p99 和测量窗口

p95=20ms 表示约 95% 的对应样本不超过 20ms。**先看样本是什么**：client TPOT 的样本是每请求平均值；Scheduler/SSE 窗口 TPOT 的样本是请求×输出事件。两个 p99 不能只因为名字相同就直接比较。

默认 `metrics.trim: 0.1` 将窗口两端各裁去 10%，减小开始和结束的不稳定影响：

- Scheduler 使用各请求输出区间的交集，再裁剪，尽量保留共同 Decode 的时间。
- 所有场景的 SSE 取全体正式请求最晚首个 token-ID 事件到最早末个事件的交集，再按 `metrics.trim` 两端各裁剪一次。所有 Rank 共用这个窗口，TPOT 和 TPS 仅计完整落在窗口内的相邻输出间隔。TPOT 报告含 P90。客户端收到输出的时间不能证明设备同步或排除其他流量。
- 请求失败或缺失、token ID 计数不完整、没有交集或任一请求在窗口内没有完整间隔时，SSE 显示 N/A。变长测试中若观测到正式轮抢占增量为正，SSE 标记 INVALID，保留 client 指标。未采集抢占数据时无法验证抢占情况。
- E2E、TTFT 和逐请求平均 TPOT 不做这项裁剪。

总体分位数合并原始样本计算，不平均各 Rank 的 p95。`repeat` 的每轮结果单独保留；本工具不会自动把多轮不同状态混成一个分位数。

### 10.4 怎么做公平比较

先确认 case 成功、APC 命中或 barrier 完成，再检查遥测和实际 BS。保持模型、量化、MTP、输入输出长度、DP/TP、数据、图/eager 模式和负载定义一致；先用 trace=off 建立基线。

LB 比较业务式吞吐/尾延迟，barrier 比较集中 Decode；不要把 barrier 人为等待后的 TTFT 当作正常线上 TTFT。不要用 `1/平均TPOT` 代替多请求系统 TPS。

MTP 默认读取 mixed/D API 的 `/metrics`。如果多个 URL 暴露的是同一组累计 series，只保留一个集群 exporter；否则会重复计数，工具会拒绝聚合。没有可靠分母时接受率为 N/A，不根据 MTP 配置值猜测。

<a id="trace-metrics"></a>
## 11. KV trace 指标字典

### 11.1 单位和统计方式

`spans_ms` 是 Python/Host 外层区间，单位毫秒；`profile_us` 是 SDK/K 内部时间，单位微秒；`bytes` 是载荷字节数。1ms=1000µs。

每类有效耗时样本分别给出 count、mean、p50、p95、p99、max。count 是事件数，不是请求数；逐层、分片、多 Rank 会产生多条事件。

### 11.2 P/D 外层事件

| 事件 | 含义 | 读数注意点 |
|---|---|---|
| `P_EXECUTOR_QUEUE` | P 任务提交到执行线程池，到线程实际开始处理的等待 | 反映软件排队，不是网络传输 |
| `P_PRODUCTION_WAIT` | 等待 P 端 KV 生产事件完成 | 是 observer 观察到的等待，不等于全部 Prefill 算子时间 |
| `P_CONTROL_RPC` | P 发起控制调用到返回 | 控制面开销，可能含对端处理；不是 KV 载荷带宽 |
| `PULL_CALL` | D 的一次 `_pull` 调用 | 可能仅提交异步任务后返回，不能认为数据已经到齐 |
| `CPU_PULL_TOTAL` | D 首次进入该批 CPU 路径 Pull，直到完成和目录发布返回 | 跨越异步提交/完成；可能包含计算依赖等待及重叠 NPU 接收 |
| `PULL_TOTAL` | D 的 NPU 路径 Pull 外层完成区间 | 包含接收流程开销，不是纯设备 READ 时间 |
| `PREPARE_PUT` | D runtime 为入库做准备的调用 | Host 准备阶段 |
| `SUBMIT_CPU_PULL` | D 请求 K 发起 CPU READ 的调用 | 提交耗时，不等于实际 READ 完成耗时 |
| `WAIT_CPU_PULL` | D 等待 K READ 完成的调用 | 已在后台执行的部分不会再次完整出现在等待中 |
| `COMMIT_PUT` | D 提交/发布入库结果的调用 | 元数据和可用性提交阶段 |
| `WAIT_COMPUTE` | D 等待计算依赖 | 可能拉长外层区间，不应归为纯链路耗时 |
| `CPU_FINISH_PUBLISH` | D `_finish_cpu_pull` 完成并发布的调用 | 可能包含上述等待和 commit 子阶段 |
| `REQUEST_KV_READY` | D 检查并成功发布请求整体 KV 可用的调用区间 | 是最终就绪发布，不是从 P 开始到请求 KV 就绪的跨机总时间 |
| `PULL_BYTES` | D 记录的成功传输片段长度之和 | 按 cpu/npu 路径分类，用于载荷计数和 K 关联核对 |

P 侧通用控制事件无法可靠分到单一传输路径时，报告放在共享阶段，不重复复制到三个场景。

**CPU_PULL 中的 CPU 指 K 鲲鹏 CPU 侧的 READ 路径；CPU_PULL_TOTAL 这个外层时间戳是在 D 侧记录的。** K 在后台实际执行 READ，D 的外层完成等待覆盖了这段工作，但这段工作可以和其它阶段重叠。因此不能再把 K 的 transfer_us 加到 CPU_PULL_TOTAL 上。

### 11.3 K 侧主 KV 入库：`K_CPU_PULL`

来自 K 的 `CPU_PULL_PROFILE mode=batch`，仅成功且能关联到本 case 的样本进入性能统计。

| 字段 | 含义 |
|---|---|
| `build_us` | 构建本次 READ 工作请求/提交计划的开销 |
| `post_us` | 向传输队列提交 READ 工作请求的时间 |
| `cq_wait_us` | 等待完成队列 CQ 返回 READ 完成的时间；CQ 是 Completion Queue |
| `transfer_us` | benchmark 计算的 `post_us + cq_wait_us` |
| `total_us` | 本次 K READ 的总时间，还包含 build 和其它软件开销 |
| `bytes` | 本次 READ 的载荷字节数 |

transfer_us 不是纯网卡线速时间；它包含软件提交和完成等待。report 当前只汇总上述时间字段，K 原日志中的 read_wrs、post_calls、waves 等其它诊断字段可直接查看原日志。

K/D 关联使用 `(region_id, region_epoch, source_id, sequence, mr_id)`：内存区域及其代次、源标识、操作序号、注册内存标识。**不能用 K 本地 batch 编号等于 D batch 编号来关联。** 缺字段、一个标识对应多个请求、日志冲突或字节数不一致时，记录未关联/歧义，排除出该 case。

#### KVAF 元数据和 READ 前地址准备

在 P、D 的 KVAF 框架环境安装可选探针。先检查，再安装：

```bash
dsa-bench install --ascend-root "$ASCEND_SRC" --connector kvaf --kvaf-metadata --check
dsa-bench install --ascend-root "$ASCEND_SRC" --connector kvaf --kvaf-metadata
```

沿用现有 session 和 trace.mode（pd-main-store、pd-npu-receive 或二者），重启 P、D 后采集新请求。用同一 case 的 P/D JSONL 运行 report。K 侧沿用原有 build_us。安装器检查源代码位置，restore 使用原有备份机制。

| 指标 | 边界 |
|---|---|
| P_METADATA_RPC | P 端按 op 计控制 RPC 往返，含连接、序列化和对端处理。request_bytes / response_bytes 是实际序列化消息体大小，不含帧头。配对 pull 单列为 pull_pair，计一次 RPC，包含 D 执行 Pull 的等待。 |
| D_METADATA_HANDLER | D 收到并解码后，到 dispatch 返回。hello/register 单列在 deployment，按本次部署 session 汇总已捕获的调用；D 探针启用前的初始化调用可能只有 P 侧记录。 |
| D_PULL_PLAN | D 拿到请求和锁后，查层布局、选接收槽、构造 block tables 到 plan_layer 完成。两条路径共享。 |
| D_CPU_PULL_PREPARE | D 从处理本批主 KV block 到准备好可提交的 CpuPullTransfer，包含 PREPARE_PUT、DDR 传输段和目标偏移计算。 |
| D_NPU_PULL_PREPARE | D 从选择 HBM batch 到构造三个地址/长度参数张量返回。统计 Host 时间，无额外设备同步。 |

metadata.operations 给出单次操作分布，metadata.per_request_sum 对各请求的有效耗时累计后取分位数，count 是有有效样本的请求数。plan 成功返回的 job 关联后续控制调用；缺失或歧义的 job 不进入请求统计。RPC、handler、计划和 READ 准备可能嵌套，请分别比较。旧日志无法补算所缺边界。

#### D 每请求接收耗时 `kv_receive_total_ms`

在 `kvaf-lb` 或 `kvaf-barrier` 启用 `pd-main-store`、`pd-npu-receive` 任一项即可采集此指标。起点是 D worker 在 `start_load_kv` 为本请求首次进入接收注册（seed）；终点是所有必需层、分块和成员满足完成条件、DDR 目录及 HBM 尾块就绪，成功发布给 Decode。一个 worker 的一次请求产生一个毫秒值。计时包含两端之间的准备、等待及重叠传输，结束于全局 barrier 释放之前。

对照 Mooncake 的 `receive_begin → ready` 时读取 `kv_trace.kv_receive_total_ms` 的 count、mean、p50、p95、p99；`kv_trace.receive_requests` 保留各 worker、请求及 generation 的明细。重复 seed 保留首次时间；缺边界、跨进程、零传输样本不进入均值。每端需核对有效 count 和实际请求数，TP 多 worker 时按 worker 解读。同一个会话复制两份同一 JSONL 不会增加次数。旧日志缺接收起点，需更新 D 侧 benchmark、重启 D worker 后重测。仅用 D JSONL 即可离线重算；K 日志用于 READ 分解。

#### Mooncake Load Balance 接收 trace

在原版 vLLM-Ascend RC2 的 D 节点安装 benchmark，并在安装 connector hook 时加上 `--mooncake-trace`。同一份文件系统上的多个 D rank 只需安装一次。补丁按旧版 trace 验证的上游源码版本校验，支持识别已由旧安装器修改且备份完整的 connector。

```bash
dsa-bench install --ascend-root "$ASCEND_SRC" --connector mooncake --mooncake-trace --check
dsa-bench install --ascend-root "$ASCEND_SRC" --connector mooncake --mooncake-trace
```

在 `scenario: mooncake-lb` 的 bench.yaml 中设置：

```yaml
trace:
  mode: mooncake-receive
  directory: /home/local_kiwi/mooncake_trace/lb-dp2
```

执行 `dsa-bench prepare --config "$CFG"`，D 的 launcher 导出 `DSA_BENCH_CONFIG="$CFG"`，重启 D 和 dsa-bench proxy。多机使用同一 deployment session（复制同一份 bench.yaml 和 .bench/deployment.json）。P 使用原生服务即可。proxy 记录请求标识与 P 返回的远端标识以关联 D trace。后续每组 input/output/concurrency 可以直接运行：

```bash
dsa-bench run --config "$CFG" --input 131072 --output 1024 --concurrency 2 --requests 2 --verbose
```

采集可见的 D 和 proxy 日志新增区间，保存在 case 的 `mooncake-window/`。文件分布在不同机器时，将该 session 的 D 和 proxy JSONL 汇总到同一目录，再运行 `dsa-bench report "$RESULT" --trace-path "$COLLECT" --verbose`。报告按 case 和远端标识匹配，JSON、CSV 和 HTML 沿用 dsa-bench 的输出。DP2/TP1 发送两个请求时应有两个有效样本。覆盖不足、事件缺失或映射有歧义时检查 trace 状态与有效 count。

`kv_receive_total_ms` 是 D 开始接收到 KV 就绪的请求耗时。`kv_read_sum_ms` 是同一请求内所有同步 READ 调用累计耗时；`queue_wait_sum_ms/max_ms` 描述接收线程排队；其余阶段分别统计元数据获取、地址准备、后处理及完成通知。metadata cache 的命中指远端元数据。JSON 的 `receive_requests`、`tasks` 可查看逐 worker、逐请求和逐读取任务明细。恢复源码使用 `dsa-bench install --ascend-root "$ASCEND_SRC" --connector mooncake --restore`。

### 11.4 PD NPU 接收：`NPU_PULL`

NPU_PULL 外层 span 是 D 调用 SDK 的 Host 时间；下面的 profile 来自 SDK。本场景固定启用 SDK profile，Host 和设备时间同时保留。

| SDK 字段 | 含义 |
|---|---|
| `host_total_us` | SDK 原生调用的 Host 总耗时 |
| `validation_us` | 参数、状态等校验开销 |
| `buffers_us` | 准备 READ 状态/队列缓冲区和计时资源等开销 |
| `register_output_us` | 为 D 侧输出缓冲区获取/注册传输访问资源的时间；不是把 KV 复制到输出的时间 |
| `event_record_us` | Host 记录起止设备事件的开销 |
| `launch_us` | Host 提交 READ kernel 的开销；提交返回不等于 kernel 执行结束 |
| `synchronize_us` | Host 等待 stream 完成的时间，可能受该 stream 的前序工作影响 |
| `event_query_us` | 读取设备事件间隔的 Host 开销 |
| `status_us` | 回读、检查 READ 执行状态等开销 |
| `cleanup_us` | READ 完成后的资源清理 |
| `complete_us` | 向源端确认 Complete/Cancel 的控制调用 |
| `host_other_us` | host_total 扣除已列 Host 子阶段后的剩余部分 |
| `kernel_event_us` | 设备起止事件之间的间隔，包含 READ 执行/等待，不是纯链路时间 |
| `kernel_event_error` | 设备计时错误标识；不是耗时，无效 kernel_event 不计入统计 |

Host 子阶段是 host_total 的分解；kernel_event 是设备时钟的另一次观察，不能再加到 host_total。当前汇总器不会自动给 NPU 接收生成有效带宽字段，不应把它与另外两条路径的带宽字段混为一谈。

### 11.5 Decode 主 KV 回读

| 事件/字段 | 含义 |
|---|---|
| `DECODE_MAIN_READ_SUBMIT` | Host 包装调用的提交区间，包含事件记录等采集操作；不表示设备 READ 已完成 |
| `DECODE_MAIN_READ.kernel_event_us` | batch_get 前后设备事件的间隔；成功完成后才记录 |
| `miss_tokens` | 本次 Get 中实际需要远端回读的 token 数 |
| `bytes` | miss_tokens × 单 token 输出字节数，不含 HBM 命中或协议头 |
| `read_id` | 当前采集器中的 READ 序号，用于区分样本 |
| `request_ids`、`layer`、`rank` | 该 batch 关联的请求集合、层和 Rank |
| `DECODE_TRACE_DROPPED` | 待完成采集队列达到上限，跳过本次采集；原 READ 仍执行 |

miss=0 时 bytes=0，不意味着事件时间一定为零；检查、提交和本地路径仍有耗时。

### 11.6 带宽、采集状态和质量检查

有效带宽采用十进制 GB/s：`bytes / (duration_us × 1000)`。当前输出 K_CPU_PULL 的 total_us/transfer_us 带宽，以及 DECODE_MAIN_READ 的 kernel_event_us 带宽；它们是**逐操作有效带宽的分布**，不是把并发节点聚合后的集群吞吐。

K/D bytes 是同一份入库载荷的两次观测，不能相加。不同层/Rank 的时间可能并行，也不能相加当端到端时间。所有时间差都在各自主机/设备时钟域内计算，不拿 P、D、K 的绝对时间戳直接相减。

| 状态/诊断字段 | 如何处理 |
|---|---|
| `COLLECTED` | 已获得该场景要求的观测；不证明每一层、每一个 Rank 全覆盖 |
| `PARTIAL` | 有部分数据，但缺必要阶段、出现错误/无效数据或丢事件；先看原因再使用数值 |
| `UNAVAILABLE` | 没有可用观测；不是耗时为零 |
| `coverage` | 实际观察到的角色/Rank 标签，用来检查明显缺失；K 关联信息取自 D，不是完整 K 节点清单 |
| `unlinked_k_samples` / `ambiguous_k_samples` | K 样本无法关联/关联有歧义；检查 K 补丁、日志范围和 D 字节事件 |
| `unmatched_events` | 无法归入当前 case 等情况，目录含其它 case 时也会出现 |
| `failed_events` | 调用或采集失败事件数；status=ok 也不替代 KV 内容正确性校验 |
| `invalid_lines_or_intervals` | 无法解析、非法时间或无效 profile 等数据数目 |
| `dropped_events_reported` | 日志队列报告的丢事件数量；同时检查 DECODE_TRACE_DROPPED |
| `TRACE_CHECKPOINT` / `TRACE_END` | 采集检查点/正常关闭标记；异常杀进程可能来不及输出 |
| `TRACE_INCOMPLETE` | 释放检查时仍有未完成的 Pull 采集上下文 |

不要只看 COLLECTED：同时检查未关联、失败和丢事件。在线结果缺 K 日志时，入库场景可能为 PARTIAL；收集后离线 report 再分析。

<a id="results"></a>
## 12. 结果文件、状态和常见问题

### 12.1 查看结果

```bash
dsa-bench report results/<run-id> --verbose
dsa-bench report results/<run-id>/<case-id>/summary.json --json
```

默认 `--short` 展示场景、输入、负载、进度和主要结果；`--verbose` 增加配置、Rank 和窗口细节；`--json` 将最终机器可读结果写 stdout，进度/诊断写 stderr。展示模式不改变采集方式。

每轮有 config.json、index.json；每个 case 有 summary.json、metrics.csv、prompts.jsonl。barrier 还保存 events.jsonl 和控制报告。缺失指标用 null/N/A，不填零；结果会记录输入数据、地址和路径，但不保存 API key 的值。

| 状态 | 含义 |
|---|---|
| `PASSED` / `FAILED` | 对应测试/请求完成及校验是否通过，仍需结合具体层级和原因 |
| `SKIPPED_CAPACITY` | 容量预检不允许目标负载，未发送该轮 Prefill |
| `TARGET_NOT_MET` | 实际 BS 没有满足目标；保留性能数据并明确标记 |
| `UNAVAILABLE` / `PARTIAL` | 该项遥测不可用或不完整，不等于整个推理必然失败 |

<a id="measured-examples"></a>
### 两份实际报告怎么读

| | KVAF Barrier 小测试 | KVAF LB 长输入 |
|---|---:|---:|
| P / D 拓扑 | 各 DP2 TP1 | 各 DP2 TP1 |
| 每请求输入 / 输出 | 8192 / 128 | 131072 / 1024 |
| 负载与结果 | 每 Rank 目标 BS=1，2/2 成功，TARGET_MET | 全局并发 2、共 2 条，2/2 成功 |
| 客户端平均 TTFT / TPOT | 798.850 / 18.823 ms | 3758.264 / 18.362 ms |
| 吞吐 | Scheduler Decode 窗口 105.607 token/s | 客户端输出窗口 107.458 token/s |

Barrier 在放行前看到两个请求都达到 KV Ready，放行后由 Scheduler 验证 BS。LB 的两个请求各落到一个 D Rank，报告只给出客户端观察到的输出速度。上表两列的输入长度、测量窗口都不同，适合用来认识字段。

长输入 LB 的 D 接收窗口平均是 **3392.172 ms/请求**。窗口从 D 建立接收状态到 KV 全部就绪，包含等 P 产出各层 KV 的时间。两条请求共入库 **656 MiB**，D 和 K 各记录 656 MiB，成功关联 128 个 K 批次。另有 **296 MiB** 经 NPU 接收路径。D 每请求累计花 **46.65 ms** 生成 Pull 计划、**20.32 ms** 准备 CPU 路径、**130.29 ms** 准备 NPU 路径。这些操作可能并行。该报告覆盖 D 和 K，要查看 P 发出 plan 到收到回复的往返时间，还需收集同一 session 的 P JSONL。

`report --json` 顶层是列表。只分析一条 case 时可这样读取已合并的数据：

```bash
dsa-bench report "$RESULT" --trace-path "$COLLECT" --json > report-with-trace.json
python3 - <<'PY'
import json
with open("report-with-trace.json") as f:
    [case] = json.load(f)
g = case["kv_trace"]["scenarios"]["pd-main-store"]
print(g["status"], g["events"].get("K_CPU_PULL", 0), g["bytes"])
PY
```

### 12.2 常见问题

| 现象 | 优先检查 |
|---|---|
| doctor 连不上服务 | YAML 地址/端口、容器网络、服务日志；本机 status 只说明本工具进程存在，不保证远端可访问 |
| 配置摘要不一致、提示重新 prepare | 服务相关 YAML 改过但 deployment.json 或运行进程仍旧；prepare 后同步并重启 |
| APC cached_tokens 缺失/不足 | 缓存开关、prompt tokens details、Rank 路由、缓存是否被驱逐 |
| batch=32 被拒绝 | 实际 max_num_seqs、HBM、KVAF DDR/接收槽位和输出/MTP 余量，不能只增客户端 batch |
| Decode trace 提示 eager | P/D 都加 --enforce-eager 并重启；本版不支持图回放采集 |
| 有 D trace，没有 K 数据 | 是否安装并编译补丁、启动 K 前是否 source 环境、是否收集 stderr、关联字节是否一致 |
| MTP 为 N/A | 是否有 draft/accepted counters、exporter 是否重复、计数器是否因重启清零 |
| 双机没有全局 Scheduler TPS | 尚未验证共同主机时钟域，工具不会把未对齐时间强行合并 |
| 卸载拒绝覆盖 | 安装后的受管理源码被再次修改；先审查差异，不要直接删除保护记录 |

<a id="restore"></a>
## 13. 停止服务、关闭采集和卸载补丁

只停止 benchmark 启动的 proxy/coordinator：

```bash
dsa-bench services stop --config /absolute/path/bench.yaml
```

它不会停止 vLLM、KVAF CPU server 或其它 NPU 进程。也可用 `services proxy`、`services coordinator` 前台启动，再由自己的进程管理工具托管。

**日常关闭采集**：设置 `trace.mode: off`，prepare、同步配置与 k-trace.env，按新环境重启 P/D/K。无需卸载源码补丁；barrier 必要的调度/容量观测仍存在。

**彻底移除接入**：先停止相关 P/D/K 服务，确认没有正在运行的实验，再执行：

```bash
dsa-bench install --ascend-root /path/to/vllm-ascend --connector kvaf --restore --check
dsa-bench install --ascend-root /path/to/vllm-ascend --connector kvaf --restore

dsa-bench install --kvaf-root /path/to/KVAF-Develop --restore --check
dsa-bench install --kvaf-root /path/to/KVAF-Develop --restore
```

只安装了 Mooncake hook 时使用 `--connector mooncake`，未安装 K 补丁则不需要 KVAF restore。恢复 K 源码后重新编译、部署，再重启；恢复 Python 后重启 P/D。安装后的人工修改或损坏备份会使恢复被拒绝。

空闲 coordinator 重启允许 D 重新注册；活动 epoch 中重启会中止该轮，可能需要清理/重启 D。KVAF 对端实例变化按原生部署要求恢复，必要时同时重启 P，不能跳过 generation 校验。

<a id="reference"></a>
## 14. 完整配置项参考

下面的“默认”指省略该字段时的行为。`init` 模板可能显式填入示例值，如 batch=[1,2,4]；修改配置时以 YAML 实际内容为准。未知字段、类型错误和负载参数冲突会直接报错。CLI 覆盖只作用于本轮，不写回 YAML。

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
| `data.length_policy` | exact | exact 要求长度相等；truncate 明确允许截短更长行，不补齐短行；变长 APC 使用 preserve 保留原长 |
| `data.dataset_seed` | 1024 | 变长 APC 抽样顺序和每个样本的目标输出长度 |
| `test.kvaf_budget` | 变长二选一 | GLM KVAF 每 Rank HBM 容量预算，见 KVAF 变长示例 |
| `test.rank_token_budget` | 变长二选一 | 单个 Rank 的输入和正式输出累计预留上限 |
| `test.output_range` | 变长必填 | 每条请求在 min 到 max 之间抽取目标输出长度，含两端 |
| `test.max_model_len` | 变长可取 mixed.max_model_len | 按输入长度加该样本目标输出筛选 |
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
| `trace.mode` | off | off 或 pd-main-store、pd-npu-receive、decode-main-read 的组合（KVAF）；mooncake-lb 可选 mooncake-receive |
| `trace.directory` | .bench/trace | 服务端落盘根目录，按 deployment session 分目录 |
| `trace.paths` | [] | 本机/共享/已收集 trace 文件或目录；空则扫描 trace.directory |
| `results` | results | 结果根目录 |

没有 GPU memory utilization、KVAF DDR 地址等服务启动参数：这些继续在 vLLM/KVAF 启动脚本中维护，避免重复配置。本工具不会承诺自动发现所有并行参数，无法独立核实的值标成“配置声明”。


<a id="compatibility"></a>
## 15. 适配范围、测试与代码位置

本次修改基于 benchmark 的 `refactor/unified-benchmark`，commit `2d6406c5e4d28c6f6af8480e802d3a025f020205`。
框架接入核对版本为 vllm-ascend `v0.30.0rc2-develop` 的 `f9bf84aab5b3ddba243cf5e02e13e8cff2aa69f3`；
KVAF 补丁基线为 `codex/cpu-pull-hbm-reference` 的 `7912517c2443afd30288e8d1a8e6f0b48679ab06`。
K 侧安装器也适配 KVAF-Develop/main 的 95a14f1c，复用 READ 线程时逐批更新日志标识。
安装不要求分支名一致，但相关接口和补丁上下文必须兼容。

barrier 会核对 Scheduler、KV 管理器等关键方法的语义指纹，当前适配
Scheduler/AsyncScheduler/RecomputeScheduler/AsyncRecomputeScheduler 和 FullAttentionManager 共享 block pool。
仅 platform/connector 文件不变不能证明整个框架兼容。遇到不兼容应适配代码，不要删除检查。

```bash
python3 -m pip install -e '.[test]'
python3 -m pytest -q
python3 -m compileall -q dsa_bench pd_barrier
```

CPU 测试覆盖配置校验、请求流程、变长计划、容量检查、指标聚合及补丁安装和恢复。实机采集覆盖情况以每轮报告为准。

| 位置 | 内容 |
|---|---|
| `dsa_bench/config.py`、`cli.py` | 配置与命令入口 |
| `dsa_bench/workflows.py`、`proxy.py` | 测试流程与代理 |
| `dsa_bench/metrics.py`、`reporting.py`、`trace.py` | 指标计算、展示及 KV 事件关联 |
| `dsa_bench/install.py` | vLLM hook 安装与恢复 |
| `dsa_bench/install_kvaf.py`、`kvaf_patch.py` | KVAF 本地安装器和内置补丁 |
| `pd_barrier/` | Scheduler 屏障、容量控制及服务端采集 |
| `tests/` | 不依赖 NPU 的自动化测试 |

历史 .env 和 phase 专用脚本不再作为本分支入口，使用本 README 的 YAML 和 dsa-bench 命令。
