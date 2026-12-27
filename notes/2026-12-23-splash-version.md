# 2026-12-23 · Mac mini 上的 Splash 用哪个版本做实验？

## 先对齐版本

| 入口 | 核查结果 |
| --- | --- |
| [官方最新稳定版 1.9.1](https://github.com/incoai/splash/releases/tag/1.9.1) | 12 月 21 日发布，核查时上游 main 与发布标签均为 `4250b86` |
| 9931 日常服务 | 外置盘 1.9.1-pr1419，`4cf7fa4`。[比稳定版多一个提交](https://github.com/incoai/splash/compare/1.9.1...4cf7fa469d84fec365f71334d30b16d7f924397b)，支持 [GGUF LoRA](https://github.com/incoai/splash/pull/1419)，尚未合入上游 |
| 第一课独立构建 | 1.9.0 + `lesson/01-m6-moe` 补丁，保留用于复现 |
| 原全局命令 | `~/.local/bin/splash` 指向 1.8.0，已随旧版移除。未给日常服务重设全局入口 |

日常启动器位于 `/Volumes/yiming/AI-Models/runtime/splash-1.9.1-pr1419/run`。下一轮独立实验用 `4cf7fa4` 作基线，保留 LoRA、DFlash2、NVFP4 KV 和专家按需加载。1.9.1 已改进 Qwen4 的 Prefill 临时内存、长对话续接读盘和前缀复用，修复了 DFlash2 草稿校验。发布说明的 15% 是另一个模型 Muse Glimmer 1.5 的结果。

## 首个 token 为什么慢？

只读 9931 的 [5 次状态快照](2026-12-23-splash-version/counters.json)，保留计数器，未发送推理请求。首份快照含 339 个引擎首 token 样本。按[引擎的等待归类](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/engine/Engine.cpp#L593-L616)，各项累计毫秒除以各项合计，57.48% 在处理请求自身的 Prefill，24.42% 在执行 Decode，17.45% 在处理其他请求的 Prefill，余下约 0.65%。多个请求可以同时等待，同一段时间可被计入多次。

后续两个采样区间，HTTP 和引擎首 token 样本数都各增加 1。相邻累计值相减得到下表。HTTP 与引擎计时起止点略有不同。

| 样本序号 | HTTP 首 token 耗时 | 引擎归到自身 Prefill | 等其他 Prefill 或 Decode |
| --- | ---: | ---: | ---: |
| 340 | 87.32 秒 | 86.89 秒 | 0 秒 |
| 341 | 20.37 秒 | 20.29 秒 | 0 秒 |

这两次优先查自身 Prefill。前两份快照间约 25.54 秒，输出 token 没有增长，Prefill 专家读取计数增加 3.49 GiB。该区间只覆盖一段请求。[源码计数](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/ExpertStoreStats.hpp#L43-L60)包含预读，不能当作 SSD 物理读取量。读取与 GPU 执行会重叠，目前无法据此判断 GPU 空等了多久或统一内存带宽是否饱和。

## 下一步只改一个变量

1. **先定位 Prefill 等待。** 对照未插桩版本，在独立构建记录[等待预读和按需读取](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/ExpertStore.cpp#L737-L817)与 GPU 执行区间。对齐时间轴，区分被计算覆盖的读盘和拖慢下一步的等待。第一课合并调度有 [`!weights.stream` 条件](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L309)，日常路径不能直接套用那次收益。
2. **再单测 Decode 预读。** 首份快照按 `1 - read / routed` 算，Prefill 常驻命中率 86.67%，Decode 99.46%。Decode 的 571,672 次未常驻路由中，488 次由完整预读覆盖。部分预读仍可能有用。A 保留现状，B 仅跳过 [Decode 对下一层的预测预读](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/ExpertStore.cpp#L1231-L1254)，保留本层后续轮次和 Prefill。固定输入、缓存起点、贪心采样和生成长度，交替 AB / BA。先比输出 token ID，再看每 token 耗时、间隔 P95、专家读取字节、磁盘读取及换页增量。
3. **暂缓扩大缓存。** 5 次采样内存压力均为 warning。1.9.1 的 `--expert-file-cache on` 默认关闭，使用预算外可回收内存，[源码会检查内存压力和余量](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/WeightSource.cpp#L189-L207)。留到压力正常时另做对照。

以上是运行观察和实验计划，尚未测得优化增益。另见[此前单请求记录](2026-12-23-profiling.md)。
