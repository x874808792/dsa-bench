# 原版 RC2 + MooncakeConnectorV1：Load Balance KV Trace

## 目录

- [场景和修改范围](#场景和修改范围)
- [安装与回滚](#安装与回滚)
- [启动和测试](#启动和测试)
- [收集和生成报告](#收集和生成报告)
- [指标解释](#指标解释)
- [请求关联与质量检查](#请求关联与质量检查)
- [离线验证](#离线验证)

## 场景和修改范围

适用于 native_apc_package 的 --pd-disag --pd-mode load-balance：
Proxy 选择 P/D，P 完成 Prefill，D 使用 MooncakeConnectorV1 主动拉取 P 的 KV。
保留原负载均衡、缓存和调度行为；不增加 Barrier，不调用设备全局 synchronize。

原版代码没有这些细分统计。安装器只修改 vllm-ascend 中的
vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py，
并在同目录放入 mooncake_bench_trace.py。无需修改 vLLM Core、Mooncake C++ 或 KVAF。
Benchmark 中增加统计模块、安装/报告脚本和 Proxy 映射日志；原性能计算保持不变。

验证基线：
- vllm-ascend releases/v0.30.0rc2 commit：7d825229c77025cfb185a010c25819c1214b9450
- connector Git blob：e31a2e808faa7d290d210cf1ca6d7de773d24548

分支名可能移动，安装器检查文件内容，不仅检查版本标签。
如果节点文件不同，安装器拒绝修改，需要先核对实际版本，不要删除校验。

Trace 默认关闭。每个进程写独立 JSONL，只记录 ID、时间、端点、字节数和状态，
不记录 prompt、token 内容、KV 内容、原始内存地址或认证信息。
实现使用加锁 JSONL 写入，存在 CPU/磁盘开销。正式比较性能应同时跑 Trace 关闭/开启对照，
不要将开启 Trace 的性能无条件当作原版无观测开销性能。

## 安装与回滚

在 P、D 节点各自运行 vLLM 的 Python 环境中执行。下面路径按你的实际目录修改：

~~~bash
git clone -b codex/mooncake-load-balance-trace https://github.com/x874808792/dsa-bench.git
cd dsa-bench/native_apc_package

python3 -c 'import vllm_ascend; print(vllm_ascend.__file__)'

python3 scripts/install_mooncake_trace.py \
  --ascend-root /vllm-workspace/vllm-ascend --check

python3 scripts/install_mooncake_trace.py \
  --ascend-root /vllm-workspace/vllm-ascend
~~~

--ascend-root 指向包含 vllm_ascend/ 的源码根目录，不是 vllm_ascend/ 本身。
先停止相关服务后安装，再重新启动；已运行的进程不会自动加载修改。
原文件保存在 mooncake_connector.py.before_bench_trace。
重复安装同一版本是幂等的；若安装后又被其他工具修改，安装器拒绝覆盖。
helper 文件也不能被另一版同名工具静默覆盖。

回滚（停服务后执行）：

~~~bash
python3 scripts/install_mooncake_trace.py \
  --ascend-root /vllm-workspace/vllm-ascend --restore
~~~

回滚后重新启动 P/D。仅临时关闭记录时，取消下文两个环境变量并重启即可。

Proxy 使用本分支 native_apc_package/examples/disaggregated_prefill_v1/
load_balance_proxy_server_example_pd.py；无需向它安装 Ascend 补丁。

## 启动和测试

P、D、Proxy 启动前分别设置相同 RUN_ID，各自使用本地目录：

~~~bash
export MOONCAKE_BENCH_TRACE_RUN_ID=lb-8k-bs1-001
export MOONCAKE_BENCH_TRACE_DIR=/home/local_kiwi/mooncake_trace/lb-8k-bs1-001
mkdir -p "$MOONCAKE_BENCH_TRACE_DIR"
~~~

在容器中启动服务时，这两个变量必须进入容器和 Worker 环境。
写入 benchmark 的 .env 不会自动让已经运行的 P/D/Proxy 看到它们。
P 侧记录收到完成通知；主要时长来自 D，不依赖跨机器时钟同步。

沿用已跑通的 P/D MooncakeConnectorV1 服务参数和 Proxy 的 P/D 实例列表，
只改为本分支的 Proxy 文件并继承环境变量。
保持原 Load Balance 模式，不加 decode-barrier、指定 rank 或同步等待。

Benchmark 使用你原先已跑通的 Load Balance .env，先做小规模验证：

~~~bash
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode load-balance \
  --input 8192 --output 1024 --batch-sizes 1
~~~

再按实际需要运行 128Ki / 1Ki：

~~~bash
python3 scripts/benchmark_native_apc.py \
  --pd-disag --pd-mode load-balance \
  --input 131072 --output 1024 --batch-sizes 1
~~~

模型长度、并发容量和端点配置仍需满足原 Benchmark 要求。
Trace 不自动调整测试参数或禁用 Prefix Cache。
为了区分 input/BS，第一版建议一组参数一个 RUN_ID/目录；
更改环境变量需重启相关进程。若在同一服务生命周期内扫多组，
报告会聚合目录中所有请求，应自行按请求 ID 分组，不把不同 BS 混成一个性能结论。
不要为了隐藏首次握手而额外 warmup；报告会区分元数据冷/热请求。

## 收集和生成报告

将 P、D、Proxy 的 JSONL 复制到分析节点，保留来源子目录，例如：

- collected/p/
- collected/d/
- collected/proxy/

可使用 rsync -avP；容器内日志需先确保在挂载目录中。
收集前等待请求和通知完成，避免复制仍在追加的文件。
报告只读文件，不连接运行中的服务。

~~~bash
python3 scripts/report_mooncake_trace.py collected \
  --run-id lb-8k-bs1-001 \
  --out results/mooncake-lb-8k-bs1-001
~~~

输出：

| 文件 | 内容 |
|---|---|
| requests.csv | 每个 D Worker 中每条请求的总耗时、各阶段累计耗时、关联 ID 和质量状态 |
| tasks.csv | 每个拉取任务的队列等待、元数据、准备、读取时间与字节数 |
| summary.json | 成功且有实际读取请求的 mean/p50/p95/p99；冷/热元数据分组、异常数量 |
| report.html | 可直接打开的汇总表和质量提示 |

多 TP 时，同一逻辑请求可能有多行，每行对应一个 Worker。
不把多个 Worker 的耗时相加；当前汇总单位也是 request-per-worker。
多机不直接相减 perf_counter_ns 时间戳。
summary 中的分位数采用排序后线性插值。

--strict 在数据不足、失败、不完整或有采集警告时返回 2，默认保留结果并返回 0。
没有 stream_end 通常表示服务仍在运行，或退出时未执行 atexit，不自动证明请求丢失；
报告会提示，逐请求是否完整另外检查。缺少尾标记时 strict 也会拒绝验收。
复制重复文件会按 stream_id + seq 去重；冲突、序号缺口和截断行会提示。
valid_for_comparison=false 时应先检查原因，不直接使用聚合值下结论。

## 指标解释

| 字段 | 含义 |
|---|---|
| kv_receive_total_ms | D Worker 针对该请求开始 start_load_kv → 所有任务和后处理完成、即将发布接收完成标记。不是 P Prefill 时间，也不是 TTFT。 |
| routing_dispatch_ms | 同一个请求在 start_load_kv 中生成任务并完成入队的跨度；后台任务可以已经开始，不能再与其他阶段机械相加。 |
| queue_wait_ms（tasks） | 单任务入队 → _handle_request 开始。含线程池等待和同一远端端点的串行排队。 |
| queue_wait_sum_ms / queue_wait_max_ms | 请求所有任务等待时间之和 / 最大值；sum 不是请求墙钟等待。 |
| metadata_fetch_ms（tasks） | 未命中缓存时获取远端布局元数据的函数耗时：socket、ZMQ 往返、解码和缓存。命中时为 0。 |
| metadata_fetch_sum_ms | 请求各任务元数据获取耗时之和。冷/热分组按是否至少一次 miss。 |
| transfer_prepare_ms（tasks） | 远端元数据可用后，读取布局、构造地址与长度列表的 host 时间；包括这一区间的代码和日志开销。 |
| transfer_prepare_sum_ms | 各任务本地传输准备时间之和。 |
| kv_read_ms（tasks） | batch_transfer_sync_read 接口调用耗时，不是排除引擎内部开销后的纯链路时间。 |
| kv_read_sum_ms | 各次读取接口耗时之和。并行时可能大于接收总时间，这是正常的。 |
| kv_postprocess_ms | 所有拉取任务完成后 _reformat_pending_kv_caches 的 host 函数时间。可能仅进行空操作，不表示 NPU kernel 精确耗时。 |
| completion_notify_sum_ms | 通知 P 释放并等待 ACK 的各次函数耗时之和。接收完成标记先发布，因此该项不强行包含在接收总时间中。 |
| completion_poll_wait_ms | 接收完成标记前的打点 → Worker get_finished 取出结果的时间，不包括之后 Scheduler/Worker 执行 Decode 的延迟。 |
| bytes | 实际提交给读取接口的 length_list 总和；失败可能只传了一部分，因此失败行不能当作已成功传输字节数。 |
| metadata_cache_hits / misses | 各任务查询布局元数据缓存的命中/未命中次数。 |
| notification_failures | ACK 异常或通知事件缺失次数。 |

不能把各列累计值简单相加等同于 total：多任务可能并行，通知也可能与完成上报重叠。
“等待元数据返回”已经包含在 metadata_fetch，“等待读取完成”已经包含在 kv_read，
没有再重复加进 queue_wait。

原版 INFO 日志 KV cache transfer ... took 包含地址构造，却不包含队列和首次元数据查询，
口径与这里的 kv_read_ms、kv_receive_total_ms 都不同。

## 请求关联与质量检查

D 记录自己的 request_id，以及 ReqMeta 中的 remote_request_id（P 内部 ID）、
remote_engine_id。Proxy 记录传给服务的请求 ID 与 P 返回的 ID、实际 P/D 端点。
报告通过 run_id + remote_engine_id + remote_request_id 关联，不裁剪 ID 后缀，不假设 P/D ID 相同。

Proxy 每个 HTTP 尝试都有独立 attempt_id；重试会保留多条尝试事件。
如果多个路由记录匹配同一 P ID，标记 ambiguous，不强行归为某一次尝试。
requests.csv 展示候选 proxy_request_ids / proxy_attempt_ids。
缺少 Proxy 日志时仍能分析 D 的耗时，但不能保证与客户端 Benchmark 逐请求对应。
这个版本不会修改现有 Benchmark 的 summary.json，也不会自动合并 TTFT 等结果。

状态：
- OK：时间链完整、无失败、实际调用了读取。
- ZERO_TRANSFER：无远端读取（如缓存命中或 virtual）；单独计数，不混入传输性能分位数。
- FAILED：读取/元数据/后处理失败。原代码清理流程可能仍发布完成标记，Trace 不据此误判成功。
- INCOMPLETE：缺少阶段事件、通知/ACK 不完整、同一 Worker 请求 ID 被重复使用等。

这些打点不证明设备 kernel 精确起止，也不证明所有 D 同时 Decode。
它们用于解释普通 Load Balance 下 PD KV 的开销。

## 离线验证

不依赖 torch、NPU 或 vLLM 的测试：

~~~bash
python3 -m unittest discover -s tests -p test_mooncake_trace.py -v
~~~

要额外验证原始源码补丁、安装幂等性、回滚以及真实 _handle_request 方法：

~~~bash
export MOONCAKE_TRACE_UPSTREAM_FILE=/path/to/unmodified/mooncake_connector.py
python3 -m unittest discover -s tests -p test_mooncake_trace.py -v
~~~

该文件必须是上面固定 commit 的原始 connector（可使用安装前备份）。
未提供该变量时，源码集成测试明确 SKIP。
GitHub Actions 会下载固定 commit 并运行该项；它不是 A5 实机验证。
