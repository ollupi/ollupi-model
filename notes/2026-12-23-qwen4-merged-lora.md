# Qwen4 能否省掉运行时 LoRA？

## 12 月 24 日更新 · 优先选新版

后续开发以 Splash 最新正式版为准。本次核对为 [1.9.1](https://github.com/incoai/splash/releases/tag/1.9.1)（`4250b866`）。模型采用 v6 AD-IQ4_XS 的两份 GGUF，省略 `--lora`，不用 PR #1419。DFlash2 是独立的草稿模型，可单独控制。第一课的旧分支与旧版 LoRA 路径的分析仅保留作历史对照。

最终选择 [AtomicChat v6 AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/v6)。下文的 v1.8 用于对照之前的秩 1 适配器。v6 更新了共享专家，不能再叠加旧版 alpha 1.8。配套的 Repair 可选，单独存放。下载固定到 `dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd`，两个分片的 SHA-256 与调研时 main 的相同。

| v6 量化 | 主分片 | PLE | MMLU-Pro / 140 | MATH / 100 | BBH / 60 | 合计 / 300 |
|---|---:|---:|---:|---:|---:|---:|
| AD-Q4_K_M | 24.50 GB | 14.08 GB | 108 | 92 | 60 | 260 |
| **AD-IQ4_XS** | **22.63 GB** | **12.80 GB** | **107** | **94** | **58** | **259** |
| AD-IQ3_S | 19.57 GB | 11.52 GB | 114 | 97 | 56 | 267 |

[发布者评测](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF#accuracy-by-benchmark)用 llama.cpp、两张 A100、同一组题、单个随机种子，三版均带 Repair。IQ4_XS 比 Q4_K_M 少答对 1 题，主分片小约 1.87 GB。IQ3_S 再少约 3.06 GB，样本分数更高，缺少中文编程和长上下文的直接对照。IQ4_XS 兼顾权重精度和主分片大小。文件大小不能直接换算成常驻内存或 M6 速度。

读取 v6 AD-IQ4_XS 的两份 GGUF 头部，共 912 个张量。主模型 40 层的共享专家保持 Q8_0。路由专家 Gate 和 Up 各 30 层为 IQ4_XS，10 层为 Q5_K。Down 有 30 层 Q4_K、10 层 Q5_K。输出头是 Q8_0，PLE 是 Q4_1。另存的 [Repair](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/blob/v6/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf) 只含 `output.weight.lora_a` 与 `output.weight.lora_b`，秩 8。它不会触发共享专家和路由专家的 LoRA 分支，若加载仍有输出头的额外工作。未测试 Splash 加载、DFlash2 接受率或性能。

## 12 月 23 日调研 · 对应本机旧适配器的版本

**有对应的预合并版。** [AtomicChat 的发布说明](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF#choose-a-gguf-version)把原始 1.8 与 v6 分开。若要保留当前编辑方案，选 [v1.8 文件目录](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/v1.8) 的两份同名配套分片，不再挂载原 LoRA。首页的 v6 已改动共享专家，另有可选的 Repair LoRA。两版文件名相同，不能只看文件名辨认。

## 本机用的是哪一份？

本机原始适配器的 SHA-256 为 `d9f44af775ba702c6f4ca89febedff25b2823865fab25c85a33622df9ffc9042`，与[发布文件](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/blob/main/Qwen4-35B-A3B-Uncensored-LoRA.gguf)一致。Splash 加载的副本只有 `adapter.lora_alpha` 这个字段改变，从 1.0 改为 1.8。适配器秩为 1。

```text
本机     W → UD 量化 → 推理时计算 W量化·x + 1.8·B(Ax)
预合并   W → BF16 阶段合并 1.8 的更新 → AD 量化 → 推理时计算 W合并量化·x
```

这是单个投影的示意。量化会舍入，两条路径的输出可能不同。前者直接挂在量化底模上，后者采用[发布者的 BF16 编辑方案](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF#original-18-build-measurements)。此外，LoRA 能让模型改变行为，具体能否加载由引擎和适配器格式共同决定。

## 32 GB Mac mini 的候选

| 权重 | 主分片 | PLE 分片 | 总文件大小 |
|---|---:|---:|---:|
| 当前 UD-Q4_K_XL，不计外置适配器 | 24.72 GB | 11.52 GB | 36.24 GB |
| AtomicChat v1.8 AD-Q4_K_M | 24.5 GB | 14.1 GB | 约 38.6 GB |
| AtomicChat v1.8 AD-IQ4_XS | 22.6 GB | 12.8 GB | 约 35.4 GB |

本机按文件长度计算，候选按 [v1.8 文件列表](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/v1.8)取近似值。优先关注 AD-Q4_K_M，主分片与当前最接近。若更看重内存余量，再考虑 AD-IQ4_XS。两个候选的全量权重均超过本机统一内存。[Splash 支持分片 GGUF](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/docs/models.md#L785-L793)，也能[按需读取 PLE](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/GgufImage.cpp#L838-L849)。文件大小不等于运行常驻内存。没有验证这两份 GGUF 的具体张量布局、视觉投影或 DFlash2 兼容性。

本次没有找到由 AtomicChat 明确标注为 1.8 编辑的 UD-Q4_K_XL。例如 [mecha-factory 的 UD-Q4_K_XL](https://huggingface.co/mecha-factory/Qwen4-35B-A3B-Uncensored-GGUF) 采用 OpenUncensored 的编辑，来源不同。

## 对优化研究的意义

预合并后不带适配器运行，可以绕开[上节分析的 LoRA 专属分支](2026-12-23-splash-decode-review.md)，仍然要执行普通共享专家。要分离运行时 LoRA 的成本，最直接的对照是保持同一份 UD 底模、同一构建、相同输入 token 序列与上下文，单独切换 LoRA。更换成 AD 版还会改变底模数值、量化布局和路由，适合评估整体替代方案。此次只核对资料和本机文件，未下载模型或运行推理。
