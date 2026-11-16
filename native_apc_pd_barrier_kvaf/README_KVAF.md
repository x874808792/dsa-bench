# KVAF PD Decode Barrier：最小适配包

本包以已交付的 Phase2 0.2.1 为基础，保留 Mooncake 模式，新增 KVAF barrier 专用 Proxy、多资源准入及可选传输采集。**仅完成 CPU 验证；没有 A5、真实 KVAF SDK、NPU/DDR 数据面实测。** 固定目标为 P/D 同数量 DP、TP1、PP/PCP/DCP1、独立 Rank HTTP endpoint。支持分支的整请求 KV Ready 后全局放行，允许 P 逐层/chunk 传输；不实现边到层边 Decode。

适配源：TX-POC/vllm-ascend-v0.30.0rc2 的 0d1480b7f694f0413d3acbc03cd636ae6b1ee156；SDK 接口参考 TX-POC/KVAF-Devlop 的 74c3fc491a257bae73356da54eafb08e1e9e4e45。本包不重新编译或修改 SDK，不更换 PDKVWorker。部署脚本逐文件验证已审查源码摘要，未知改动拒绝安装；不能强制跳过校验。实际 vLLM 核心仍执行原语义指纹校验，版本标签相同不保证通过。

## 文件与兼容性

- integration/schedulers/gate/client/protocol：保留现有接口；KVAF 配置通过独立环境变量文件读取，不往严格的 PDConfig 中塞未知字段。
- kvaf_proxy.py：独立 barrier-only Proxy，复用原生 D-first rendezvous 协议，固定 P_i/D_i，无业务重试；只支持单条 token-id prompt 的 /v1/completions。原 load-balance Proxy 不受影响。
- kvaf_support.py：Worker 实际空闲 DDR slots、接收槽位、Target layer 数容量快照；保留原生 block 预算（保守限制，不承诺最大容量）。开始一轮前 Worker 必须空闲，下一轮等待 Worker 资源排空。
- kvaf_observer.py：关闭时只有容量快照；开启时有界队列异步写 JSONL。SDK 模式复用 batch_get_raw_addr(profile=True)。保持原 state/sequence 成功检查、原 Prepare/Submit/Wait/Commit/恢复流程。
- install_kvaf_barrier.py：实际只修改 Ascend platform.py 和 pd/connector.py 两个文件，各插入调用；其余关键原生文件只验证摘要。备份和恢复支持。patches/kvaf/ 中完整文件仅供安装器按摘要应用，勿手工覆盖未知版本。
- scripts/summarize_kv_trace.py：独立离线汇总传输记录，不跨机器相减单调时间，不相加嵌套/重叠阶段。

## 1. 安装（P、D、Coordinator/Runner 环境）

保留原目录，新解压本包：

```bash
cd /home/local_kiwi
unzip native_apc_pd_barrier_kvaf.zip
cd native_apc_pd_barrier_kvaf
python3 -m pip install -e . --no-deps
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -v
```

在 P 和 D 的实际源码环境中运行：

```bash
python3 scripts/install_kvaf_barrier.py \
  --ascend-root /home/c00612283/vllm-ascend-v0.30.0rc2
```

若已经安装 Mooncake 的旧 platform hook，先用其原安装器恢复，再安装本补丁。未知本地修改不应自动覆盖，需重新适配。无需重新编译 Ascend C++，但 Python 服务必须重启。回滚：相同命令增加 --restore。

KVAF K 服务和初始化协调器沿用分支已验证配置。**28998 的 KVAF 初始化协调器与1998的 benchmark Coordinator 是两个服务，不能互相代替。** 保留 P/D/K 的已匹配 SDK 和 KVOP 构建。

## 2. 创建 benchmark 配置

Runner/Coordinator 机器：

```bash
cd /home/local_kiwi/native_apc_pd_barrier_kvaf
mkdir -p logs results
python3 - <<'PY'
import json,secrets
from pathlib import Path
p=Path('barrier.token')
if not p.exists():
    p.write_text(secrets.token_hex(32));p.chmod(0o600)
c=json.loads(Path('configs/kvaf-benchmark.example.json').read_text())
c['barrier']['token']=p.read_text().strip()
Path('configs/kvaf-benchmark.json').write_text(json.dumps(c,indent=2))
Path('configs/kvaf-benchmark.json').chmod(0o600)
PY
```

将同一个 configs/kvaf-benchmark.json 安全复制到 P 和 D；无需打印 token。所有 D 同一轮使用相同 run_id，重新部署建议更新 run_id。capacity_dir 为每台 D 本地目录，Worker/Scheduler 必须同容器可见，不能在多主机之间共享同一容量文件目录。trace_dir 各机本地写，后续分别收集。

P、D 启动前均设置：

```bash
export A5_BENCH_KVAF_CONFIG=/home/local_kiwi/native_apc_pd_barrier_kvaf/configs/kvaf-benchmark.json
```

默认 kv_trace=off。不要在 kv_connector_extra_config 中添加 benchmark_barrier；否则原 PDConfig 会拒绝。原 Connector、worker-cls、KVAF build_dir/source_tp0_only 保持不变。

## 3. 将 P/D 启动脚本改成每 Rank 一个 HTTP 入口

保留你提供的所有 KVAF、模型、网卡等参数，只改以下部分，分别保存 node_p_kvaf.sh、node_d_kvaf.sh。必须编辑原脚本的对应行，不能在后面重复添加参数。

```bash
export ASCEND_RT_VISIBLE_DEVICES="${BENCH_NPU_DEVICE:?由launch_kvaf_dp.py设置}"
```

vllm serve 部分替换为：

```bash
--port "${BENCH_API_PORT:?}" \
--tensor-parallel-size 1 \
--data-parallel-size "${BENCH_DP_SIZE:?}" \
--data-parallel-size-local 1 \
--data-parallel-rank "${BENCH_DP_RANK:?}" \
```

P 保留 --data-parallel-address 141.62.38.12、RPC 13389；D 保留 141.62.38.24、RPC 13489。TP/PP为1，保留 --enable-expert-parallel，不把全局 DP size 改成1。两侧 --max-num-seqs 至少设4才能扫BS1/2/4；它影响初始化分配，必须重启。P 使用 --no-enable-prefix-caching，D也保持该值。

D kv_port 保持31000，Connector 自己加 global DP rank；不要在每Rank脚本重复加一次rank。P decode_endpoints 保留全部 D 控制端口31000～31007（不是HTTP端口）。最大长度必须容纳 input+output，131072输入配1024输出不能用max-model-len131072。

确保 export A5_BENCH_KVAF_CONFIG 传入每个进程。原脚本 cd 到 Ascend源码可以保留，但不能设置指向旧 benchmark 的PYTHONPATH。用实际 Python 在 /tmp 导入 pd_barrier 确认是本新目录。

先启动 benchmark Coordinator：

```bash
nohup python3 -u -m pd_barrier.server \
  --host 0.0.0.0 --port 1998 --dp-size 8 \
  --token-file /home/local_kiwi/native_apc_pd_barrier_kvaf/barrier.token \
  --events results/coordinator.jsonl > logs/coordinator.log 2>&1 &
echo $! > logs/coordinator.pid
```

D 节点启动：

```bash
python3 scripts/launch_kvaf_dp.py --devices 0,1,2,3,4,5,6,7 \
  --dp-size 8 --api-start-port 8200 --node-script /实际路径/node_d_kvaf.sh
```

P 节点启动：

```bash
python3 scripts/launch_kvaf_dp.py --devices 0,1,2,3,4,5,6,7 \
  --dp-size 8 --api-start-port 8100 --node-script /实际路径/node_p_kvaf.sh
```

--devices 可选择空闲物理卡；logical rank 从0开始，与物理卡号分离。--dry-run 只打印映射。启动器不扫描或杀死其他任务；退出时只清理自己启动的进程组。两个节点应在同一环境版本下运行。各Rank的IP和API端口必须与 routes.dp8.json 相符。

建议先DP2验收：两侧 --dp-size 2、各选两张空闲卡，Coordinator --dp-size 2，routes数组只留各前两项，P decode_endpoints只保留实际启动的31000、31001，.env DECODE_DP_SIZE=2。不是只改Runner一个值。

## 4. 启动 KVAF 专用 Proxy

在能被D访问的节点启动（示例D节点）：

```bash
python3 -m pd_barrier.kvaf_proxy \
  --routes configs/routes.dp8.json \
  --host 0.0.0.0 --port 1999 \
  --public-url http://141.62.38.24:1999 --timeout 600
```

替换之前监听1999的Proxy；不要两个Proxy同时监听。public-url必须是D能回调的地址，不可用0.0.0.0。Proxy只支持benchmark显式Rank请求，非barrier业务请用分支原生Proxy。该Proxy面向可信测试网络；若部署在不可信网络，应在外层做访问控制，后端API key由Runner OPENAI_API_KEY透传。

## 5. 准备输入与运行

使用原有独立token-id JSONL，BS4/DP8至少32行，每行至少8192 token，第一KV块不同。不要复制同一个prompt凑行数。将已有prompt复制到新包prompts目录，示例文件名需换成实际文件。

若没有足够数据，可在已安装模型 tokenizer 的环境生成合成负载。它用于固定长度吞吐测试，不代表自然语言质量，MTP接受率也随内容变化；off/host/sdk对比必须复用同一文件：

```bash
python3 scripts/prepare_barrier_prompts.py \
  --tokenizer /home/models/GLM-5.3-w4a4c8-mxfp4 \
  --input 8192 --count 32 --output prompts/barrier-8k-32.jsonl
```

```bash
cat > .env.kvaf <<'ENV'
SERVED_MODEL_NAME=glm
DECODE_DP_SIZE=8
A5_BENCH_PD_PROXY_URL=http://141.62.38.24:1999
A5_BENCH_BARRIER_URL=http://141.62.38.24:1998
A5_BENCH_BARRIER_TOKEN_FILE=/home/local_kiwi/native_apc_pd_barrier_kvaf/barrier.token
A5_BENCH_PROMPTS_JSONL=/home/local_kiwi/native_apc_pd_barrier_kvaf/prompts/barrier-8k-32.jsonl
A5_BENCH_TIMEOUT_SECONDS=600
ENV
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode decode-barrier --env .env.kvaf \
  --input 8192 --output 1024 --batch-sizes 1,2,4 \
  --window-trim 0.1 --results results/kvaf_off
```

结束后自动打印既有E2E/TTFT/TPOT/TPS/MTP/BS表。KV细分数据用下一节独立汇总，不伪造一个合并的传输时间。原单值KV字段仍为N/A。

```bash
python3 scripts/validate_barrier_report.py results/kvaf_off/<epoch-id>/summary.json
```

## 6. 配置 KV 传输采集

编辑 configs/kvaf-benchmark.json 的 kv_trace，然后重启P/D；Coordinator配置没有变更时无需为此单独升级，但重启D后按原规则重新启动Coordinator清空旧实例注册。

| 值 | 开销与数据 |
|---|---|
| off | 默认；不装传输计时wrapper，不写trace，仅执行容量快照和原有Scheduler遥测 |
| host | Host单调时钟阶段计时、真实segment字节、P线程池排队与生产事件等待；后台写JSONL |
| sdk | 包含host，并打开KVAF原生NPU raw READ profile与设备event；开销更大 |

配置示例只修改：`"kv_trace": "sdk"`，`"trace_dir": "/home/local_kiwi/kvaf_trace/run001"`。每次不同采集实验使用新的trace_dir，避免混合历史轮次。

K侧可独立复用SDK已有采集，不需改代码；在启动K服务的同一个shell设置后重启K及其连接的P/D：

```bash
export KVAF_CPU_PULL_PROFILE=1
export KVAF_CPU_PULL_PROFILE_EACH=1
export KVAF_CPU_PULL_PROFILE_WARMUP=0
```

K输出原生 CPU_PULL_PROFILE 的 build/post/cq_wait/total_us、bytes等。K环境变量不跟随P/D JSON自动设置。SDK版本需符合前述基准。K侧目前没有补请求关联ID，**K统计只能作为独立服务侧profile，不能直接逐请求匹配到D trace，也没有实现K线程调度延迟。**这两个增强不包含在最小包中。

测试后将P、D各自trace目录复制到汇总机器的不同子目录，例如 collected/P、collected/D，避免同名覆盖：

```bash
python3 scripts/summarize_kv_trace.py /实际路径/collected > results/kv_transfer_summary.json
cat results/kv_transfer_summary.json
```

汇总包含各阶段count/mean/max、CPU/NPU有效segment字节、SDK profile各字段统计及丢事件数量。TRACE_CHECKPOINT/TRACE_END 中非零dropped表示该trace不完整，不能作为完整传输量证明。仅提供的文件参与统计，未收集的P/K数据不会自动补齐。P进程持续运行可读已逐行flush的记录；完整实验应在所有请求完成后收集。生产事件等待不是整层计算时间；P_CONTROL_RPC可能混入初始化RPC，应按request_ids非空过滤请求阶段。

## 7. 指标定义

| 指标 | 统计口径 |
|---|---|
| E2E | 客户端发送到流结束，逐请求mean/p50/p95/p99（ms） |
| TTFT | 客户端发送到首个非空文本，含资源准备/屏障等待（ms） |
| TPOT | Scheduler相邻输出观测间隔除该请求新增实际token数；各Rank mean/p50/p95/p99，MTP下不等于逐token设备发射间隔 |
| Decode TPS | 完整落入窗口的输出区间token总数/窗口时长；窗口边缘不插值略保守；共同窗口取各请求首尾输出观测交集并裁两端各10% |
| 全局 TPS | 有共同可验证单调时钟时各Rank同窗口TPS之和；跨机器无同步证明时N/A |
| MTP接受率 | 窗口内上游验证器accepted draft/有效draft，扣grammar-invalid，不含bonus token，按token数加权；无draft为N/A |
| BS | 窗口内逐步活跃调度请求数，分布与step达标比例；未达标保留指标 |
| P_EXECUTOR_QUEUE | 提交到发送线程开始；按layer任务记录，可能关联多个请求 |
| P_PRODUCTION_WAIT | 发送线程等待既有生产完成event的Host时间，不新增同步 |
| PLAN_HOST | D接收计划调用Host耗时，可能含资源/metadata等待 |
| WAIT_COMPUTE | D等待前序计算完成event时间 |
| PREPARE_PUT/SUBMIT_CPU_PULL/WAIT_CPU_PULL/COMMIT_PUT | 各SDK调用Host耗时；WAIT包含RPC/远端执行/轮询，非纯网络时间 |
| DDR_DIRECTORY_PUBLISH | Commit后目录发布函数Host耗时 |
| CPU_PULL_TOTAL/PULL_TOTAL | 包含子阶段，PULL_TOTAL还可能含Runtime锁等待；不能与子项相加 |
| NPU_PULL | raw READ SDK整个调用Host耗时；sdk模式同时保留原生profile |
| kernel_event_us | SDK设备stream raw READ算子事件区间，含WQE与CQ等待，不是纯网络；不与Host等待相加 |
| REQUEST_KV_READY | Receiver成功发布后的本地完成标记；start/end只覆盖最后一次发布函数，不是整请求KV准备耗时 |
| bytes | sum(segments.lengths)，按generation/layer/block范围/path/batch/sequence等去重，不用整个MR大小 |

本版不跨P/D/K单调时钟相减；不自动计算跨机端到端KV延迟、纯网络带宽或CPU服务排队时间。首次MR注册、K内部任务关联、Decode阶段DDR Get的独立细分计时未包含。现有多阶段时长相互重叠，不可求和作为整请求传输时长。

## 8. 验收与性能干扰

1. off模式，先DP2 BS1/2/4，事件中所有请求KV Ready早于唯一全局释放，实际请求/usage齐全，DRAINED后再下一轮。
2. DDR容量负例和max_num_seqs负例均在准入阶段拒绝，不能放行到中途OOM；不自动降低BS。
3. host、sdk各用独立目录重复同样负载；与off比较E2E和Decode指标。时间戳、队列、JSON和设备event都有额外开销，性能基线以off为准。off也仍有原barrier/Scheduler遥测成本，并非零开销原生服务。
4. 传输失败保持原生事务恢复，不重发READ、不提前释放源/目标内存。失败case不算正常性能样本。
5. DP8前验证跨轮资源回收，再扩至长输入。max-model-len、DDR大小、接收槽和原生blocks均限制容量。
6. 非整块输入仍受当前benchmark的block对齐限制，未开放尾部case；不能因Connector支持尾部就宣称本benchmark已覆盖尾部验收。
