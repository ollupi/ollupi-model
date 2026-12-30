# 第三方声明

[MIT 许可证](LICENSE)适用于 Ollupi 自行编写的代码，包括 [ai](ai/) 启动器和针对本地启动脚本的 `patches/ai-*.patch`。上游代码及其原有声明、下载的运行时和模型文件保留各自的许可。

## 安装器下载的文件

[下载清单](ai/ollupi_ai/download.py)固定了来源、版本和文件摘要。仓库不包含下列模型权重或 Splash 二进制包。表中链接指向相应版本的许可文件。

| 用途 | 来源 | 上游许可 |
| --- | --- | --- |
| 推理运行时 | [incoai/splash 1.9.2](https://github.com/incoai/splash/releases/tag/1.9.2) | [Apache-2.0](https://github.com/incoai/splash/blob/1.9.2/LICENSE) 和[第三方声明](https://github.com/incoai/splash/blob/1.9.2/THIRD_PARTY_NOTICES) |
| 主模型的两个 AD-IQ4_XS 分片 | AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF | [Apache-2.0](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/blob/dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd/LICENSE) |
| 草稿模型和配置 | incoai/Qwen4-35B-A3B-DFlash2 | [Apache-2.0](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/blob/c57d1bbcaafd9d1f76926faeec721d46328d4272/LICENSE) |
| 视觉投影文件 `mmproj-BF16.gguf` | unsloth/Qwen4-35B-A3B-GGUF | [Apache-2.0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/LICENSE) |

## 补丁和实验代码

- [Splash 实验补丁](patches/README.md)和 [A/B 实验目录](notes/2026-12-24-splash-ab/)中的差异文件包含上游源码片段。Splash 1.9.0、1.9.1 和 1.9.2 的原有代码沿用 [Apache-2.0](LICENSES/Apache-2.0.txt)。各版本的第三方声明见 [1.9.0](https://github.com/incoai/splash/blob/1.9.0/THIRD_PARTY_NOTICES)、[1.9.1](https://github.com/incoai/splash/blob/1.9.1/THIRD_PARTY_NOTICES) 和 [1.9.2](https://github.com/incoai/splash/blob/1.9.2/THIRD_PARTY_NOTICES)。
- [GGUF Matrix 补丁](patches/splash-1.9.1-pr1445-gguf-matrix.patch)将 [Splash PR #1445](https://github.com/incoai/splash/pull/1445) 的读法移植到另一个内核。[IQ4 实验](scripts/iq4_gate/gate.metal)单独测试 Splash 的列计算路径。
- [IQ4_XS 常量表补丁](patches/splash-1.9.1-iq4xs-const-table.patch)使用了来自 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 ggml 量化表。其 [MIT 声明](LICENSES/ggml-MIT.txt)保留了 ggml 作者的版权信息。
