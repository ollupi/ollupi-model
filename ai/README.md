# Ollupi AI

在 macOS 上用 `ai` 启停本地模型、查看 Splash 的实时生成速度、管理内置 SSD 上的权重副本。命令行使用 Python 3.10+ 标准库和系统 Bash。安装包不含模型、推理引擎或个人配置。

## 安装

在仓库的 `ai/` 目录中运行。开发安装会让后续源码修改直接生效。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ai --version
ai list
```

也可以用 `python -m pip install .` 安装固定副本。不安装时可在当前目录运行 `python3 -m ollupi_ai --help`。没有模型盘也能查看帮助和运行测试。

## 指定模型目录

`AI_HOME` 默认指向 `~/AI-Models`。如果模型在其他磁盘，设置为包含 `models` 和 `runtime` 的目录。下面的卷名是示例，目录名含空格时保留引号。

```bash
export AI_HOME="/Volumes/Model Disk/AI-Models"
ai check
ai --dry-run qwen4 performance
ai qwen4 performance
```

只需要准备使用的后端。启动 v6 需要以下结构。模型分片名和版本在 [settings.py](ollupi_ai/settings.py) 中定义。只使用自己信任的运行时目录。

```text
$AI_HOME/
├── models/
│   ├── qwen4-atomic-v6/AD-IQ4_XS/       两个 GGUF 分片及 SHA256SUMS
│   ├── qwen4/mmproj-BF16.gguf
│   └── splash-dflash2/                  config.json 和 model.safetensors
└── runtime/splash-1.9.1-arm64-macos26/  Splash 发布包，含 python、install、engine
```

普通版 Qwen4 使用 `models/qwen4/UD-Q4_K_XL/` 和 `runtime/splash-1.9.0-arm64-macos26/`，也可以用 `SPLASH_BIN` 指定普通版入口。旧版模式及 LoRA 快捷命令保留，需另备相应运行时与适配器。命令不会自动下载缺失的模型。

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

## 内置盘缓存

```bash
ai cache
ai cache warm qwen4-v6
ai cache clear qwen3-asr
ai cache limit 40
ai cache trim
AI_SSD_CACHE=off ai qwen4 performance
AI_SSD_CACHE=full ai qwen4 performance
```

- 默认缓存目录为 `~/Library/Caches/ollupi-ai`。上限 40 GiB，复制时为系统保留 25 GiB。调低上限或执行 trim 可能立即淘汰闲置副本。
- 两套 Qwen4 默认只复制 PLE 分片，第一片链接到原件。full 复制两个 GGUF，切回 ple 会释放第一片副本。运行时仍需连接模型盘。其他模型按整组缓存。
- 缓存未命中时等待写锁并复查。同一模型只复制一次，已缓存的其他模型可直接启动。使用中的副本受共享锁保护，空闲副本按最近最少使用顺序淘汰。锁只覆盖通过本命令启动的进程。
- 复制后核对 SHA-256。空间不足或复制失败时，普通启动回退到原件，显式 warm 报错。warm 和 clear 省略名称时只针对 qwen4-v6。用 `ai cache help` 查看模型名，`ai --dry-run cache clear all` 只预览。

## 开发与验证

```bash
python3 -m unittest discover -s tests -v
python3 -m pip wheel --no-deps . -w dist
```

[cli.py](ollupi_ai/cli.py) 负责参数解析与菜单，[launch.py](ollupi_ai/launch.py) 组装进程和环境，[services.py](ollupi_ai/services.py) 判断服务与权重位置，[stop.py](ollupi_ai/stop.py) 校验并停止服务，[monitor.py](ollupi_ai/monitor.py) 采样性能，[cache.py](ollupi_ai/cache.py) 管理模型清单、锁、校验和淘汰。测试使用临时文件和模拟计数器，不需要加载模型。
