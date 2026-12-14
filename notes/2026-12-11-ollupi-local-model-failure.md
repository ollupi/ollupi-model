# 2026-12-11 · Ollupi 调本地 qwen4 报 "model request failed"

## 现象

Ollupi 里用本地模型（Qwen4）时，聊几轮后或工具调用时报：

```
run: model call: model request failed; check the selected connection and try again
```

## 本机环境（实测）

- 推理服务：llama.cpp server，`127.0.0.1:9931`，模型 `qwen4` =
  `/Users/jintiao/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（MoE 35B / 3B 激活，Q4_K_XL）
- `n_ctx = 65536`，`total_slots = 1`（单槽位）
- Ollupi 连接填的是 `http://127.0.0.1:9931/v1`，地址正确
- 机器内存压力很大：系统可用 6%，swap 15.3G 用掉 14.3G
- Ollama（11434）里 0 个模型，已停掉，不会自启（无 LaunchAgent）

## 这条错误的来源

`ollupi/pkg/llm/connection.go` 的 `safeRequestError` 只保留三类错误（context 取消、deadline、空闲超时），
HTTP 状态码错误会带 `(HTTP %d)`，其余一律折叠成上面那句笼统文案，**原始错误被丢弃，也没有写日志**
（`~/Library/Logs/Ollupi/local-server.log` 里只有 workspace 警告）。

所以：**看到这句话意味着失败不在 HTTP 层**——是连接被重置/流被截断/SSE 解码失败这类传输层问题，
而真实原因目前在任何地方都查不到。

## 已排除的

用 `scripts/probe.py`（同 Ollupi 的请求形状：stream + stream_options.include_usage + tools +
tool_choice=auto + parallel_tool_calls）实测 9931：

| 场景 | 结果 |
| --- | --- |
| 普通流式 | 正常，约 35 tok/s |
| 带 tools 的工具调用 | 正常，返回 tool_calls |
| 回传 `reasoning_content` + tool_calls | 正常 |
| `content: null` + tool_calls | 正常 |
| `enable_thinking: false` | 正常 |
| 4 路并发（单槽位排队） | 全部完成，38–55s |
| 提示词超 65536 | **HTTP 400**，`exceed_context_size_error`，Ollupi 会显示 `(HTTP 400)` 而非本句 |

## 测出来的真实瓶颈

慢，非常慢，而且随轮次变长急剧恶化（单槽位 + 内存换页）：

- 4 条消息 / 约 30k tokens：**首字节 132.7s**
- 8 条消息 / 68k tokens：直接 400（超过 65536）
- 24k tokens 的单轮：98s 才出第一个字

Ollupi 侧对应两个限制：`pkg/llm/idle.go` 的 3 分钟空闲超时（这期间没字节就判 idle，
但它的文案是 `llm: the provider sent nothing for 3m0s`，与本次报错不同），
以及连接上声明的 context limits 如果不等于 65536，压缩时机就会错（小了浪费，大了必 400）。

## 下一步

1. 先让错误自述（改 ollupi 代码，两行）——`safeRequestError` 里把原错误记下来：

   ```go
   func safeRequestError(err error) error {
       slog.Warn("llm: the request failed", "err", err)
       ...
   ```

   或者把 `err` 通过 `%w` 带出去。下次复现就能直接看到是 reset、EOF 还是解码失败。

2. 把 `calls` 设成 1（server 只有 1 个槽位），避免多路请求排队到空闲超时。
3. 连接里的 context limit 对齐 65536，让 Ollupi 在溢出前压缩。
4. 关 thinking（`enable_thinking: false`）或换更小的量化，把单轮从几分钟压到几十秒——内存和延迟是这台机器的瓶颈。

## 2026-12-12 · 阈值边界实测（更新）

用户反馈：**只要 context 触及压缩阈值就容易报错**。实测这个边界：

| 提示词 | 生成 | 结果 |
| --- | --- | --- |
| 45,041 tokens | 367 | 正常，`finish=stop`，首字节 107s |
| 60,053 tokens | 5,483（撞满 65,536） | **干净收尾**，`finish=length`，收到 `[DONE]`，全程 210s |

结论：**服务端在撞满 n_ctx 时是正常结束的**，不会产生传输层错误。所以用户看到的那句
`check the selected connection` 不是“撞墙”造成的，只能是连接/进程在那一刻断了（或压缩调用本身失败）。
需要打了 slog 补丁的构建复现一次才能定位。

如果阈值处看到的是 `the answer was cut off by the model's output limit`，那对应下面这个 bug。

### 顺带发现：OpenAI 兼容路径丢掉了输出预算

- `pkg/llm/connection.go:54` 的 `begin()` 返回 `limits.Answer(input)`，
- `anthropic.go:34`、`gemini.go:41` 都把它用作 `MaxTokens`，
- 但 `openai.go:34` 是 `_, release, err := c.begin(...)`，**预算被丢弃，请求里从不发 `max_tokens`**，
- llama.cpp 默认 `n_predict: -1`（`/props` 确认），于是生成没有上限，一轮就能把剩余窗口吃光。

受影响的是所有 OpenAI 兼容连接（本地模型全走这条）。修法是一行：`params.MaxTokens = openai.Int(int64(maxTokens))`，
但要注意 thinking 开着时提前截断会让思考被打断，`Output` 值得给足（如 8192）。

### 已改的代码

`pkg/llm/connection.go`：`safeRequestError` 里加了一条 `slog.Warn("llm: the model request failed", "err", err)`，
保留原始错误（未提交，`git -C ../ollupi diff` 可看）。`go vet ./pkg/llm/` 通过。

### thinking 现状

Ollupi 不发该字段时，Chat template 默认 `reasoning_effort='high'`；模板支持 `xhigh|high|low|off`，
`enable_thinking=false` 与 `effort≠off` 同时出现会抛异常。用户决定保持 thinking 开启（本地跑，不在意算力）。

## 2026-12-12 · 新症状：HTTP 500

```
model request failed (HTTP 500); check the selected connection and model
srv operator(): got exception: {"error":{"code":500,"message":"Failed to parse tool call
arguments as JSON: ... invalid string: missing closing quote; last read: '\"G=OllupiProtocol/...
for n in ...; do awk -v re=\"^public (struct|enum|typealias) $'"}}
```

含义：llama.cpp 在服务端把模型吐出的**工具调用参数**当 JSON 解析失败，所以整轮报 500。
样本里模型在拼一条超长 shell 单行命令（第 408 列时引号还没闭合）。

实测边界（`scripts/toolcut.py`、`scripts/toolwall.py`）：

| 场景 | 结果 |
| --- | --- |
| `max_tokens` 卡在 120–800，命令需要 3000 字符 | 干净，`finish=length`，`args_len=0`（服务端直接丢弃不完整的调用） |
| 60k 提示词 + 长工具调用 | 工具调用在撞墙前写完，正常 `tool_calls` |

所以截断本身不一定 500；更像模型把 JSON 写坏了（长命令里的引号/转义），或者参数写到一半就停。
SDK 侧：`shouldRetry` 对 `>= 500` 会重试，`retries = 8`——还看到 500 说明同一上下文下稳定复现，不是抖动。

对策：给够输出空间（`Output` 16384，thinking 常先吃 2–3k）；在系统提示/AGENTS.md 里要求命令保持简短、
避免嵌套引号、复杂逻辑写成脚本文件；Ollupi 侧可把这个 500 映射成「模型的工具调用格式错误」并给出重试建议。

## 模型真实参数（/v1/models + /props + GGUF 头，2026-12-12）

| 项 | 值 |
| --- | --- |
| 文件 | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（arch `qwen4exp`，GGUF v3，911 tensors）|
| 量化 | UD-Q4_K_XL，llama.cpp 报 `Q4_K - Medium`，文件 36.2 GB |
| 参数量 | **56,376,690,560（56.4B）**，与文件名里的 35B-A3B 不一致 |
| 层数 / 头 | 41 层，16 heads，**2 个 KV 头**，embd 2048，key/value 各 256 |
| 词表 | 248,320，eos `<|im_end|>` |
| 训练上下文 | 1,048,576 |
| 运行上下文 | **65,536**（`total_slots: 1`）|
| KV cache | **5.12 GiB @ 65536（82 KiB/token，f16）** |
| 版主 | llama.cpp build `b12977` |

含义：权重是 mmap 的（两个分片 24.72 + 11.52 = 36.2 GB），llama.cpp 按需从 SSD 缺页读入，
冷页不进内存，所以 32 GB 的机器能跑——代价是每次新提示词都要从磁盘读冷页，这才是首字节 100s+ 的根源。
实测内存状态（`vm_stat`，page 16 KB）：active 12.6 GB、inactive 12.5 GB、free 147 MB，
inactive 里就是可回收的模型文件页，和“一部分体积放在 SSD”一致。

真正不能换出的固定开销是 KV cache（5.12 GiB **匿名内存**，不跟文件走）加计算缓冲。
降 n_ctx 到 32768 可把它减到 2.56 GiB；换更小量化则直接减少缺页量。
