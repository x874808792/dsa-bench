# 不重启服务，按测试轮次采集 Mooncake trace

服务端 `MOONCAKE_BENCH_TRACE_RUN_ID` 和 `MOONCAKE_BENCH_TRACE_DIR` 可以长期保持不变。
新脚本 `scripts/run_mooncake_trace.py` 在 benchmark 前记录各个 trace 文件的末尾位置，
benchmark 退出后只读取新增字节，直接生成本轮报告。不修改 vLLM、不安装新补丁、不重启服务。

## 正常文件的用法

在能直接读取 D 和 Proxy 实时 trace 的容器中执行。下例适用于 D=DP2、TP1；
预期逻辑请求数为 `2 * bs`。一次包装只测一个 input/output/bs 组合。

```bash
mkdir -p logs
set -o pipefail
SESSION="$(date +%Y%m%d-%H%M%S)"
for bs in 1 2 4; do
  python3 -u scripts/run_mooncake_trace.py \
    --trace-dir /home/local_kiwi/mooncake_trace/lb-dp2-8k-bs1-001/d \
    --trace-dir /home/local_kiwi/mooncake_trace/lb-dp2-8k-bs1-001/proxy \
    --expected-requests "$((2 * bs))" \
    --out "results/mooncake-128k-1k-bs${bs}-${SESSION}" \
    -- python3 -u scripts/benchmark_native_apc.py \
      --pd-disag --pd-mode load-balance \
      --input 131072 --output 1024 --batch-sizes "$bs" \
    2>&1 | tee "logs/mooncake-128k-1k-bs${bs}-${SESSION}.log"
  code=$?
  if [ "$code" -ne 0 ]; then
    echo "停止后续测试，退出码=$code；检查本轮 summary.json"
    break
  fi
done
```

日志目录名称即使包含旧的 8k/bs1，也不会影响筛选；只使用本轮新写入的事件。
输出目录必须是新目录，且不能位于实时 trace 目录内部。

## 已删除但进程还在写的文件

先按原来的恢复方法保存旧数据。仍存活进程的文件描述符也可作为实时输入，
把 `--trace-dir` 替换为多次 `--trace-file /proc/PID/fd/FD` 即可。
这些路径只在对应进程存活且 FD 未关闭时有效，必须在可见这些 PID 的容器内执行。
不要使用恢复出来的静态副本作为实时输入；它们不会收到后续事件。
脚本打开独立只读描述符，不修改服务的写入位置，也不会删除或截断文件。

## 输出和完整性

- `summary.json`、`requests.csv`、`tasks.csv`、`report.html`：本轮结果。
- `window-*.jsonl`：原样保存的新增事件，保留原始 run ID、stream ID、seq 和时间戳。
- `capture.json`：开始/结束时间、运行命令、源文件 inode 及字节区间。

使用原 `kv_trace.report.summarize()` 计算指标。服务未退出时没有 `stream_end` 是正常的；
窗口报告检查区间内部序号连续性、请求事件完整性、Proxy 映射及预期逻辑请求数量。
不会伪造 `stream_start/end` 或重编号。旧的全文件报告脚本直接读取窗口 JSONL 会提示
缺少文件头/stream_end，这是两种采集口径不同；应使用包装脚本生成的报告。

benchmark 非零退出码会保留。benchmark 成功但 trace 无数据、请求不完整、数量不符、
Proxy 映射缺失、截断/损坏等情况返回 2。统计仍保留供排查。
`valid_for_comparison` 仅代表这些完整性检查通过，不代表统计样本充足或无外部干扰。

## 运行条件

1. 测试开始前上一轮请求必须结束；测试期间不要混入其他业务流量。
   按文件追加区间采集无法识别并排除其他客户端的请求。
2. 使用 D 和 Proxy 的实时文件。远端文件需要事先提供实时共享挂载；
   脚本不自动 SSH 拉取其他节点。当前指标以 D Worker 为主，P 的辅助事件并非必需。
3. 保留正常运行中的 trace 文件，不删除、不清空、不轮转。长期运行会累积日志，
   请在维护停服后归档清理。已删除的文件可临时通过 /proc 输入继续测试。
4. 连续测试保留 APC、元数据等缓存状态，属于持续运行服务上的测试，
   不保证每轮都是冷缓存。需要冷启动对比时仍需单独控制缓存状态。
5. 取消的是“每轮必须改变服务端 run ID”的操作要求，原始 run ID 保留用于关联，
   并非把整个历史日志无差别合并。

## CPU 验证

```bash
python3 -m unittest discover -s tests -p 'test_mooncake_trace*.py' -v
```

新增测试覆盖同 run ID 连续两轮隔离、真实子进程追加文件、通过 /proc 读取删除文件、
新事件流、损坏尾行、序号缺口、截断、空采集、benchmark 失败及请求数不符。
尚未在真实 Ascend 双机环境验证。
