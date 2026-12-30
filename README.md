# ollupi-model

本地运行大模型的优化实验仓库。

## 一键安装 Ollupi AI

在 Apple Silicon Mac 上用一条命令安装 `ai`、Splash 1.9.2 和 Qwen4 v6（含 DFlash2 草稿模型和视觉投影）。需要 macOS 26 或更新版本、Git 和 Python 3.10+。首次下载约 35 GiB，全部放在内置 SSD 时建议至少有 61 GiB 可用空间。

```bash
git clone --depth 1 https://github.com/ollupi/ollupi-model.git && ./ollupi-model/ai/install.sh
```

如果已经克隆仓库，在仓库根目录运行 `./ai/install.sh`，也可以双击 [ai/安装.command](ai/安装.command)。

**使用外置 SSD** 时，将下面的卷名替换成自己的盘名，在仓库根目录执行。模型原件留在外置盘，`ai` 按可用空间管理内置 SSD 缓存。

```bash
./ai/install.sh "/Volumes/Model Disk/AI-Models"
```

安装完成后，在终端启动服务。

```bash
export PATH="$HOME/.local/bin:$PATH"
ai qwen4 stable
```

在另一个终端用 `ai status -w` 查看生成速度，`ai cache` 查看磁盘缓存，`ai stop` 停止服务。如果新终端找不到 `ai`，将上面的 `export PATH` 一行加入 `~/.zshrc`。更多选项见 [安装与配置](ai/README.md)。

## 实验与补丁

日常运行使用 [ai](ai/README.md)。`scripts/splash-qwen4*.sh` 用于复现早期双分片模型的实验，依赖本机模型文件。外置盘实验需要显式指定 [SSD 挂载点](notes/2026-12-20-qwen4-ssd.md)。各版本的补丁基线和对应提交见[实验索引](patches/README.md)。

## 用途

解决**本地运行大模型**时的优化问题，重点是：

- 推理性能（吞吐、首 token 延迟、解码速度）
- 内存 / 显存占用（量化、KV cache 管理、批处理策略）

## Qwen4 推理流程

[在线体验 Qwen4 交互动画](https://ollupi.github.io/ollupi-model/)从「我喜欢人工智能」开始，用 13 节、146 个步骤演示 Qwen4 怎样生成下一个 token。也可以[下载独立 HTML 文件](https://github.com/ollupi/ollupi-model/raw/refs/heads/main/notes/qwen4-inference/inference-3d.html)离线操作。

[推理笔记](notes/qwen4-inference.md)记录张量形状、手算示例和 Splash 源码位置。也可以单独查看[四条残差流的写回演示](notes/qwen4-inference/residual.html)。

## 第一课 · MoE 调度优化

[从 288 行输入读懂一次调度合并](notes/2026-12-23-splash-lesson-1.md)串起路由、矩阵分块、内核选择和实测结果。[交互动画](notes/2026-12-22-splash-m6/index.html)可以切换常驻专家与按需加载，观察线程组何时交接。[实验记录与复现步骤](notes/2026-12-22-splash-m6.md)保留原始对照。

[官方 Splash](https://github.com/incoai/splash) 的[组织 fork](https://github.com/ollupi/splash)用于引擎实验。本仓库保存笔记、脚本、补丁和测量记录。第一课以 1.9.0 为基线。

## 第二课 · 读懂一次推理的耗时

[交互动画](notes/2026-12-23-profiling/index.html)从一条真实 Qwen4 请求的首批延迟出发，模拟常驻专家计算与 SSD 读取重叠。[学习笔记](notes/2026-12-23-profiling.md)解释 Splash 的计时边界与计数器，区分实测、推导和未测指标。

### M6 持续生成优化

[v6 AD-IQ4_XS 优化清单](notes/2026-12-24-atomic-v6.md)按 Splash 1.9.1 正式版、无外挂 LoRA 梳理候选方案。先读 [Q8_0 输出头手算](notes/2026-12-24-q8-output.md)，看两种缩放顺序为什么会给「人工智能」打出不同的分数。

[IQ4_XS 查表实验](notes/2026-12-24-iq4-gate.md)取出专家 41 的两个真实权重，比较三种 Metal 查表方式。[交互页](notes/2026-12-24-iq4-gate/index.html)可拆解一个字节，查看两次组内同步各自的用途。

## SGLang 比赛准备

[Mac mini 单层 MoE 实测](notes/2026-12-22-moe.md)比较 5 种 Metal 执行方案，附路由样本、原始计时和 AMD 复测方法。运行 `python3 scripts/moe_metal.py notes/2026-12-22-moe/paired.csv` 可以直接查看结果。

[从 Splash 源码到 W7900D 单卡实验](notes/2026-12-22-splash-sglang-amd.md)对照 Qwen4 的 MoE、残差融合、预填充调度和混合状态缓存。用 [sglang_audit.py](scripts/sglang_audit.py) 核对本地 SGLang 源码和模型配置，无需加载权重。

## Qwen4 公共前缀实验

用两批相同的合成询价比较提示词顺序。每次请求只换型号，比较把型号放在公共报价表之前和之后的首字延迟、复用量和答对题数。脚本只依赖 Python 3 标准库，不会启动或重配服务。

在 Splash 1.9.0 的小样本中，单条消息内重排报价表没有命中缓存。用 `--system-catalog` 单独测试可信的静态系统消息时，两次均复用了 246 个输入 token 中的 224 个。[查看本机实测与 SGLang 复测方法](notes/2026-12-22-prefix.md)

已有本机 Splash 服务时，在仓库根目录运行

```bash
python3 scripts/prefix_bench.py --reasoning-effort none --rows 8 --requests 2 --rounds 1 > /tmp/prefix.json
python3 -m unittest discover -s scripts -v
```

换成 SGLang 时，先把环境变量 `SERVED_MODEL_NAME` 设为实际模型名。以下示例假定服务在本机 30000 端口，使用 [Qwen4 的聊天模板参数](https://huggingface.co/Qwen/Qwen4-35B-A3B#chat-completions-api)关闭思考。比赛镜像的参数支持情况仍需实测。

```bash
python3 scripts/prefix_bench.py --base-url http://127.0.0.1:30000/v1 \
  --model "${SERVED_MODEL_NAME:?请先设置模型名}" --template-reasoning-effort off \
  --requests 16 --concurrency 4 > /tmp/prefix-c4.json
```

脚本默认 96 行、串行，两轮顺序相反。上面的本机命令缩小到 8 行、一轮，每组 2 次正式请求。每组先单独预热一次，正式请求数由 `--requests` 指定，默认 5 次。进度写入标准错误，JSON 同时保留预热、逐条结果和汇总。正式请求有错误、截断或错价时退出码为 1。服务没有上报缓存用量时，摘要中的对应值为 `null`。

## 其他实验

- [本机 Splash 部署与复测](notes/2026-12-12-splash.md)
- [Ollupi 调用失败排查](notes/2026-12-11-ollupi-local-model-failure.md)
- [请求形状探针](scripts/probe.py)覆盖流式请求、工具和多轮并发。

## 许可证

Ollupi 自行编写的启动器、安装脚本和实验代码采用 [MIT 许可证](LICENSE)。下载的模型权重、Splash 运行时和补丁中引用的上游代码沿用各自的许可证。具体版本和来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
