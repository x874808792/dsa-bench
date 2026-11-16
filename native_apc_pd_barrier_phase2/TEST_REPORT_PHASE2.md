# Phase2 CPU 验证记录

2026-11-12：Python 3.12，`python3 -m unittest discover -s tests -q`，120 项测试通过。

新测试覆盖：窗口内低BS保留性能结果、启动窗口外BS变化、MTP多token计数、遥测丢步/损坏、跨主机时钟限制、最终输出释放后的Mixin计数、尾部遥测/重试去重。原Phase1控制面、代理、输入检查和load-balance回归同时通过。

没有A5设备实测，不包含真实传输时间、Worker执行时长、MTP接受率或Layerwise验收。保留这些限制，避免将CPU测试成功等同于真实设备指标正确。
