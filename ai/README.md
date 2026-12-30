# Ollupi AI

在 macOS 上用 `ai` 启停本地模型、查看 Splash 的实时生成速度、管理内置 SSD 上的权重副本。命令行使用 Python 3.10+ 标准库和系统 Bash。安装包不含模型、推理引擎或个人配置。

## 一键安装

需要 Apple Silicon、macOS 26 或更新版本、Python 3.10+ 和网络连接。解压后双击 `安装.command`，或进入仓库的 `ai/` 目录运行下方命令。安装完成后手动启动服务。

```bash
./install.sh
export PATH="$HOME/.local/bin:$PATH"
ai qwen4 stable
```

全新安装会下载约 35 GiB 模型和 122 MiB Splash 发布包。本机安装另预留 25 GiB 系统空间，建议有 61 GiB 以上可用空间。安装器默认使用已配置的模型盘或已有的 `~/AI-Models`。没有现成的原件目录时，原件存放在 `~/.local/share/ollupi-ai/originals/`，默认直接读取，避免重复占用。

要将原件放到外置 SSD，第一次运行时指定目录。将示例卷名替换成实际卷名。外置盘要能存放大于 22 GB 的单个文件。首次启动自动按可用空间缓存，完整缓存命中后可以离线启动。

```bash
./install.sh "/Volumes/Model Disk/AI-Models"
```

安装脚本在 `~/.local/share/ollupi-ai/venv` 安装命令并创建 `~/.local/bin/ai` 入口。若终端找不到 `ai`，将上方的 `export PATH` 加入 `~/.zshrc`。安装不会覆盖其他同名命令。已安装的机器可以直接使用以下分步命令。

```bash
./install.sh --dry-run                 # 预览完整安装，不下载或写盘
./install.sh --cli-only               # 只装 CLI 和初始化目录
ai install                             # 补齐引擎和 Qwen4 v6
ai install --source "/Volumes/Model Disk/AI-Models"
ai install splash                      # 仅安装 Splash
ai download qwen4-v6                   # 仅下载主模型、草稿模型和视觉投影
ai --dry-run install                   # 预览引擎和模型路径
ai --dry-run qwen4 stable              # 检查启动参数
```

下载来源为 [Splash 1.9.2](https://github.com/incoai/splash/releases/tag/1.9.2)、[AtomicChat Qwen4 v6 AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/v6)、[Inco DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/main) 和 [Unsloth BF16 视觉投影](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main)。安装器固定模型修订版本和 SHA-256。模型下载优先使用 Hugging Face，连接失败时尝试 hf-mirror.com。可设置 `HF_ENDPOINT=https://huggingface.co` 限定只访问官方模型站点。重新执行原命令可以续传。已有文件校验不通过时会保留并报错。

## 指定模型目录

`ai init "/Volumes/Model Disk/AI-Models"` 可以单独修改保存的原件路径，`AI_HOME` 优先于保存路径。执行 `ai list` 查看实际路径。命令会优先复用可信原件目录中已有的同版本 Splash，缺失时从 GitHub 下载到本机。旧版手工安装仍可使用原件目录下的 `runtime/splash-1.9.2-arm64-macos26`。

在自己的 Python 环境中可以用 `python -m pip install .` 安装，开发时使用 `python -m pip install -e .`。随后运行 `ai install`。

普通版 Qwen4 使用 `models/qwen4/UD-Q4_K_XL/` 和 `runtime/splash-1.9.0-arm64-macos26/`，也可以用 `SPLASH_BIN` 指定普通版入口。一键安装只准备 v6。普通版、ASR 和图像视频模型需要另外准备。

`balanced`、`eco` 和 `auto` 优先使用 `SPLASH_BIN`。未指定时，这三个模式会兼容已有的 `~/.local/bin/splash`，该文件缺失或不可执行时使用模型目录中的 Splash 1.9.0。可用 `ai --dry-run qwen4 balanced` 查看实际入口和参数。

## AtomicChat v6 内存档位

四档优先使用 Splash 1.9.2，只有 1.9.1 安装目录时仍可使用旧版。四档都启用 DFlash2、BF16 视觉投影、NVFP4 KV、单并发和 128K 上下文。可追加上下文长度，如 `ai qwen4 stable 64K`。空闲两分钟后释放模型内存，下次请求重新加载。

Qwen4 在 Splash 端默认使用 `high`，每次生成最多用 4096 个 token 思考，采样沿用模型默认值。这个预算只计算推理部分，整次输出仍受请求的输出上限约束。启动时可通过 `SPLASH_DEFAULT_REASONING_EFFORT` 和 `SPLASH_THINKING_TOKEN_BUDGET` 分别调整默认值。单次请求可用 `reasoning_effort` 和 `thinking_token_budget` 覆盖，预算设为 `-1` 可取消该次推理上限。

| 命令 | Metal 上限 | 32 GiB 减去上限 | 适用情况 |
|---|---:|---:|---|
| `ai qwen4 turbo` | 22 GiB | 10 GiB | 极速，其他应用较少 |
| `ai qwen4 performance` | 20 GiB | 12 GiB | 推荐日常使用 |
| `ai qwen4 stable` | 18 GiB | 14 GiB | 多应用同时运行 |
| `ai qwen4 saver` | 16 GiB | 16 GiB | 其他应用内存负载高 |

表中的差额还要容纳 Splash 的非 Metal 分配、文件缓存和系统开销。内存压力过高时引擎仍会拒绝启动。降低上限可能增加专家读盘次数。用 `ai status` 查看实际分配和上限。切换档位前等当前请求结束，再用 `ai stop` 停止旧服务。直接运行 `ai qwen4` 仍使用普通版 vision。

### 本机目录和离线运行

默认数据目录为 `~/.local/share/ollupi-ai/`。运行 `ai init` 后，目录结构如下。

| 目录 | 用途 |
| --- | --- |
| `originals/` | 没有指定模型盘时的新安装原件 |
| `models/` | 权重缓存池、v6 校验清单 |
| `runtime/` | 本机 Splash v6 运行时 |
| `cache/` | Splash 模型索引、KV 和历史状态 |
| `config/` | `model-home` 保存原件路径 |
| `venv/` | 使用安装脚本时创建的 Python 环境 |
| `logs/`、`benchmarks/` | 日志和基准测试 |
| `learning/` | 可选学习版的投机解码校准记录 |

在 macOS 上，首次配置会将尚不存在的 Splash 应用支持目录、ANE 缓存目录链接到本机目录，已有目录保持原样。安装不会移动用户其他软件的数据或旧版缓存。

对于已在外置盘手工准备好文件的用户，首次运行任一 v6 档位，或执行 `ai cache warm qwen4-v6` 时，命令会从原件目录安装缺少的 Splash 发布包和 SHA256SUMS，再按缓存策略准备权重。运行时先在本机选择 1.9.2 或 1.9.1，本机没有时才从原件目录安装。不会覆盖已有运行时和清单。显式设置 `AI_PERFORMANCE_HOME` 时保留手动管理方式，需自行准备该目录中的运行时和清单。`--dry-run` 不复制文件。

```bash
ai cache warm qwen4-v6 auto
ai cache
ai --dry-run qwen4 stable
```

从外置盘缓存时，v6 的 DFlash2、视觉投影和 GGUF 共用一个缓存条目，按整组上锁和淘汰。四个内存档位复用同一份缓存。完整副本命中时，根据本机清单和已校验文件的元数据启动，不需要外置盘。首次准备、淘汰后重建、使用 ple 或 off 时需要原盘。更新模型时同步更新本机清单，清除旧副本后重新 warm。

此配置把 KV 和历史状态保存在 `~/.local/share/ollupi-ai/cache/splash-kv/v6-端口号`，跨重启保留。每个端口的 Splash 缓存配额为 8 GiB，独立于下方的模型缓存上限。升级到 1.9.2 时首次需要重新处理历史提示。持久缓存中的 `splash-replies` 文件会以未加密形式保存近期回复的 token，`ai cache clear` 仅清除模型副本。

### 本机实验功能 · 持久化投机解码反馈

标准安装仍使用官方 Splash。另行安装基于 1.9.2 的学习版后，四个 v6 档位都可使用以下命令。切换引擎需要重新启动服务。

```bash
ai learning                  # 显示下次启动的引擎和已保存的反馈统计
ai learning on               # 下次启动使用本机学习版
ai qwen4 stable
# 另一个终端中执行
ai stop
ai learning off              # 下次启动使用标准版，保留历史记录
```

学习版复用 Splash 的自动验证行数决策。贪心和采样解码各自保留最近 4096 条有效反馈，每 64 个有效解码周期重新拟合接受概率。历史匹配使用按长度、深度和草稿一致性分组的衰减计数。启动预热不计入反馈。没有改动主模型或草稿模型的权重，也没有跳过目标模型验证。学习不保证速度持续增长。

记录位于 `~/.local/share/ollupi-ai/learning/qwen4-v6/splash-1.9.2/`，以模型文件指纹命名。文件包含概率特征、深度、接受标记和统计参数，不包含输入输出文本或 token ID。长请求每 256 轮保存一次，最后一个请求结束时写入剩余反馈。重启恢复上次完整写入的版本。多个进程使用相同指纹时，只有取得文件锁的进程持久化，其余进程在内存中学习。缓存清理不影响这些记录。

## 日常使用

```bash
ai menu                         # 交互菜单
ai qwen4 performance 64K       # v6，默认上下文为 128K
ai qwen4 text                   # 普通版，纯文本
ai status                       # 服务端口、实际打开的权重、缓存和吞吐
ai status -w                    # 每秒刷新，Ctrl+C 只退出监控
ai --dry-run stop               # 预览将关闭的服务、端口和 PID
ai stop                         # 关闭 Qwen4，等同于 ai stop qwen4
ai qwen3-asr                    # 本地语音服务
ai qwen3-asr transcribe "录音.m4a"
ai qwen4 dual                   # 同时启动聊天和语音服务
```

聊天服务监听本机，默认端口 9931。可用 `PORT` 和 `ASR_PORT` 覆盖端口。监控使用 Splash 的 `/status`，实时速度按相邻采样的生成 token 增量除以实际间隔计算。服务重启或计数回退后重新采样。已有服务保持原来的权重路径。

语音需要在 `runtime/omni/server`、`runtime/dual` 或 `runtime/asr` 下准备对应的本地可执行文件。图片和视频入口 `ai qwen-image`、`ai wan`、`ai fasth3` 分别使用已有的 Draw Things 或 FastH3 引擎、配置和权重。可在 [adapters](ollupi_ai/adapters/) 查看路径和启动参数。

## 停止服务

在另一个终端执行 `ai stop`，也可以在 `ai menu` 输入 `stop`。如果启动时指定了端口，停止时使用相同的设置，例如 `PORT=9941 ai stop`。已经停止的服务可以重复执行此命令。停止不会删除权重或清除 SSD 缓存。

- 默认只停止聊天服务。独立启动的语音服务用 `ai stop asr` 或 `ai stop swift` 关闭。`dual` 退出时会一并关闭它自己启动的语音服务，保留之前已有的语音服务。
- 命令检查监听进程的用户、启动参数和进程身份。无法确认目标或 Splash 仍在启动、尚未监听时会拒绝操作。
- 命令只发送一次 SIGTERM，最多等待 30 秒，超时后不会强杀。正在生成的回复可能中断，建议等回复结束后再执行。

## 共享权重缓存

所有模型共用 `~/.local/share/ollupi-ai/models` 下默认 40 GiB 的权重池。复制过程中为系统盘保留 25 GiB。Splash 运行时和 KV 缓存单独管理。

```bash
ai cache                            # 查看容量、各模型副本和使用状态
ai --dry-run qwen4 stable           # 预览缓存决策和模型路径
ai cache warm qwen4-v6              # 默认 auto，也可指定 full 或 ple
ai cache clear qwen3-asr            # 清理指定模型的闲置副本
ai cache limit 40
ai cache trim
AI_SSD_CACHE=ple ai qwen4 stable    # 本次只缓存第二片和 v6 附属文件
AI_SSD_CACHE=off ai qwen4 turbo     # 本次使用外置原件，保留已有缓存
```

- `auto` 默认优先使用完整副本。空间不足时按最近最少使用顺序释放闲置副本，跳过使用中的模型。完整副本无法容纳时，Qwen4 再尝试 `ple`，第一片链接到原件。其他模型只按整组缓存。
- 仍放不下时直接读取外置原件。一次申请完全无法满足时不会为它提前腾空缓存。切换到其他模型可能淘汰 Qwen4，之后需从外置盘重新复制。容量允许时，下一次 auto 启动可将 ple 升级为 full。
- 可以用 `AI_SSD_CACHE=auto|full|ple|off` 覆盖本次策略。显式 ple 可能把完整的第一片替换成链接。`ai qwen4 auto` 仍是普通版的自动内存档，与磁盘策略独立。
- 缓存未命中时等待写锁并复查。复制后核对 SHA-256。运行中的模型使用共享锁，保护范围限于本命令启动的进程。普通启动在缓存不可用时尝试读取原件，显式 warm 无法缓存时会报错。
- 调低上限和 trim 可能立即淘汰闲置副本。warm 和 clear 省略名称时只针对 qwen4-v6。用 `ai cache help` 查看模型名，`ai --dry-run cache clear all` 只预览。

## 开发与验证

```bash
python3 -m unittest discover -s tests -v
python3 -m pip wheel --no-deps . -w dist
```

[layout.py](ollupi_ai/layout.py) 负责目录和首次安装，[cli.py](ollupi_ai/cli.py) 负责参数解析与菜单，[launch.py](ollupi_ai/launch.py) 组装进程和环境，[services.py](ollupi_ai/services.py) 判断服务与权重位置，[stop.py](ollupi_ai/stop.py) 校验并停止服务，[monitor.py](ollupi_ai/monitor.py) 采样性能，[cache.py](ollupi_ai/cache.py) 管理模型清单、锁、校验和淘汰。测试使用临时文件和模拟计数器，不需要加载模型。
