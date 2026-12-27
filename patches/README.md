# Splash 实验基线

[安装器](../ai/install.sh)使用发布版。这里的补丁供单独复现实验使用。文件名中的版本是应用补丁前的 Splash 版本。请在独立工作树中先运行 `git apply --check`，同版本的多个补丁也可能修改相同文件。

| 基线 | 实验 | 来源 |
| --- | --- | --- |
| 1.9.0 | M6 MoE 调度、性能分析 | [第一课](https://github.com/ollupi/splash/tree/lesson/01-m6-moe)和 `splash-1.9.0-*.patch` |
| 1.9.1 | M6 对照、量化和 GGUF 读取 | `splash-1.9.1-*.patch` |
| 1.9.2 | 单独启用路由学习 | [router-learning](splash-1.9.2-router-learning.patch) |
| 1.9.2 | Qwen4 工具声明 | [f95d8246](https://github.com/ollupi/splash/commit/f95d8246075e8a58ffdf303af111edd345826a48) |
| 1.9.2 | 工具声明和路由学习 | [114cf8d2](https://github.com/ollupi/splash/commit/114cf8d20b7cb91813c395f0fcafe661f393ddfb) 已包含上述两项，另附服务文档 |
| 1.9.2 | 排除预热样本 | [8d97617e](https://github.com/ollupi/splash/commit/8d97617e1fb26765307a8525dcef32fb38882fb5) 独立于以上两项 |

需要单独的工具声明补丁时，从包含这些提交的 [Splash 仓库](https://github.com/ollupi/splash) 导出即可。以下命令在 Splash 仓库内运行。

```sh
git diff 9b9c018a f95d8246 > "${TMPDIR:-/tmp}/inline-tools.patch"
```
