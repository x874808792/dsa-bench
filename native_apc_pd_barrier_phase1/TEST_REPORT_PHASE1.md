# Phase 1 验证记录

日期：2026-11-12。环境：Linux、Python 3.12；无 vLLM/Ascend/NPU 运行环境。

## 已执行

```bash
python3 -m unittest discover -s tests -v
```

**110 tests，全部通过。** 原始输出：`test_output.log`。其中标有 PHASE 1 FAILED 的日志是 P/D 503、传输超时等故障注入的预期输出；最终 unittest 结果为 OK。

| 测试组 | 验证内容 |
|---|---|
| test_barrier_protocol.py | DP8/DP16 × BS4、精确集合、重复/过期事件、错误 Rank、提前放行、超时、容量、清理和 Epoch 不复用 |
| test_barrier_gate.py | 原版远端 KV 晋升方法被屏障阻止、部分层不等于 full ready、短 KV、接收失败、租约失效、在途 DMA 不提前释放、错误输入、首 Batch、抢占与取消 |
| test_barrier_live_contract.py | 真 HTTP Coordinator + 真后台客户端 + 原 Proxy ASGI + 明确的 CPU Scheduler/Transfer 测试桩，执行两轮并验证无 warmup；P/D 错误禁止重试；部分传输不开始 Decode |
| test_barrier_install.py | 原调度配置不变、同步/异步/Recompute 类选择、Layerwise/未知类型拒绝、源码指纹、补丁幂等与回退保护 |
| test_barrier_inputs.py | 精确长度、不填充短数据、不重复数据集、文本 tokenizer 要求 |
| 原基线 3 个测试文件 | Load Balance Decode TPS/TPOT、MTP 多 exporter、Proxy 调度与回显回归；保留旧辅助函数测试不代表开放旧路由模式 |

另已执行：

- `compileall`：新包 Python 文件语法检查。
- 对实际获取的 Ascend `platform.py` 副本执行安装、`py_compile`、回退；`cmp` 确认恢复原始字节。
- AST 指纹核对：测试用的两段上游远端 KV 状态转换方法与已核对源码一致。
- 统一入口 `decode-barrier --help` 在没有原 `benchmark.py` 的环境中可用。
- 基线 PD 指标计算、Native 混部实现、Console 实现保持原文件字节一致。

## 尚未执行

- A5 / GLM-5.3 w4a4c8 mxfp4 实机推理。
- 服务器实际版本的完整 Scheduler 构造、Ascend 自定义算子/图捕获/EP 运行验证。
- 真实 Mooncake RDMA 与 NPU 可见性验证；这里依赖 Connector 已有的整请求 completion 契约。
- DP8/DP16 真实多机 first-step skew、吞吐、TPOT、MTP 和性能开销。
- Layerwise Push 适配及六阶段传输耗时采集。

## 真机必须执行

README 中 8Ki/128、BS1 首轮，再运行 BS2/4；对每个生成的报告执行 `scripts/validate_barrier_report.py`。服务器源码不匹配时先适配，不能绕过指纹检查。

Phase 1 的 PASS 证明完整请求集合在全局释放后才进入 Scheduler、首个调度 Batch 达标；它**不证明所有 NPU Kernel 同时启动**，也不提供新模式的 Decode 性能数字。
