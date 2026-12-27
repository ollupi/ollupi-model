# Agent 与 Kernel / 推理引擎协同优化调研笔记

日期：2026-12-26  
硬件基线：Mac mini M6，32 GiB 统一内存，Splash 1.9.1，Qwen4-35B-A3B（`AD-IQ4_XS` + PLE SSD 按需读取）

## 背景与核心判断

在探讨“将 `ollupi` 积累的记忆通过后训练（LoRA/QLoRA）直接写入 LLM 权重”后，明确该路线不适合作为日常记忆存储方案：
- **硬件与格式约束**：32 GiB 本机无法直接承载 35B MoE + 20.5B PLE 的反向传播与权重合并；
- **记忆特性错配**：神经网络权重是有损压缩，无法精准增删改动态事实，且持续训练易引发灾难性遗忘；
- **更优解**：`ollupi` 侧保持稳定的静态前缀拼接（利用 Prefix Cache），并将重点转向 **Agent 与 Kernel / 推理引擎协同优化**。

---

## 研究方向

### 方向一：Qwen4 混合态快照（GDN + QSA State Checkpointing）
- **痛点**：内存中的 Prefix Cache 在服务重启（`ai stop` / 模式切换）或跨项目/多角色切换时会失效或被淘汰，导致数万 token 的记忆前缀需要重新 Prefill。
- **思路**：利用 Qwen4 中 GDN（线性注意力）隐状态固定尺寸的特性，将稳定记忆前缀计算完成后的 **GDN 状态 + QSA KV + 短卷积状态** 序列化到内置 SSD，实现“记忆卡带”式的近零 TTFT 冷启动与切换恢复。
- **待调研问题**：
  1. Qwen4-35B-A3B 单条前缀对应的 GDN 状态、卷积状态与 QSA KV 的精确字节体积；
  2. Splash / SGLang / llama.cpp 等引擎对混合注意力（GDN + Sparse Attention）状态快照与持久化缓存的支持现状。

### 方向二：Agent 任务局部性 ↔ PLE / MoE 缓存与预取协同
- **痛点**：参考 [PLE 原理分析](2026-12-24-ple.md)，当前 Decode 阶段 `SparseRowStore` 为固定 160 MiB 通用 LRU，且存在约 25%–27% 的重复读盘；32 GiB 内存下 MoE 专家与 PLE 高度依赖 SSD 按需读取。
- **思路**：
  1. **领域/项目级 PLE 热行预热（PLE Warming）**：利用 PLE 行号可由 token 2-gram / 3-gram 确定性计算的特性，在 Agent 切换项目或空闲时预先扫描高频词表/代码库/工具 Schema，提前预热 `SparseRowStore`；
  2. **任务感知的 MoE 专家缓存偏置**：根据 Agent 当前任务类型（编码、工具调用、纯文本），动态调整常驻专家与预取策略。
- **待调研问题**：
  1. 业界（LMCache / Mooncake / SGLang HiCache / MoE 预取等）在 SSD 持久化前缀缓存与专家/嵌入表协同预取上的成熟做法；
  2. 基于 `ollupi-model` 现有脚本与 Splash 机制，如何设计最小可验证实验（A/B 指标与控制变量）。

---

## 调研结果

### 1. 方向一：Qwen4 混合态快照（结论：已基本被引擎解决，不作为主攻方向）

*(经源码核查与实测验证，Splash 1.9.1 已通过 `StateCodec(int8)` + `SlotFile` + `--persistent-cache` 完整实现混合态持久化，且 `qwen4.sh` 已默认开启。实测 `A1 → A2` 在无预热下 `cached_tokens` 已达 `5792/5823`（99.5%），仅剩 `HTTP 400` 禁止纯 `system` 消息与跨重启/驱逐调优等工程细节，不具备高价值研究空间。)*

---

### 2. 方向二：Agent 任务局部性 ↔ PLE / MoE 缓存与预取协同

#### 现有痛点基线（来自本机实测）
根据 [2026-12-24-ple.md](2026-12-24-ple.md)、[2026-12-24-splash-memory.md](2026-12-24-splash-memory.md) 与 [2026-12-24-ssd-cache.md](2026-12-24-ssd-cache.md)：
- **MoE 命中率已近天花板**：`ExpertStore` 在 16.81 GiB 中常驻 9,612 / 10,240 个专家，Decode 命中率达 **99.945%**（43,732 次仅缺 24 次），但专家预读产生了 230.91 MiB 读取量。
- **PLE 行缓存命中率偏低**：PLE 表共 11.92 GiB（1.6 亿行），`SparseRowStore` 上限为 2,097,152 行（160 MiB，总工作区 216.27 MiB）。Decode 累计命中率仅 **57.17%**，且因 `adoptPrefetch=false` 存在 **24.76%–27.19%** 的重复读盘。

#### 实验 1：真实语料 PLE 局部性与预热模拟（2026-12-26 实测）
调用本机 `127.0.0.1:9931/tokenize` 真实分词，按 [ple-metadata.json](2026-12-24-ple/ple-metadata.json) 精确哈希模拟 `SparseRowStore`（上限 2,097,152 行），用同仓库 70% 文件预热后评测其余 30% **未见过的新文件**：
- **Python 代码（`ollupi_ai` + `scripts/*.py`）**：
  - 预热 30 个文件（43,417 token），仅占缓存容量 **14.3%**（298,970 行）；
  - 评测 13 个未见文件（11,869 token）：冷启动命中率 **43.09%** $\rightarrow$ 预热后 **59.35%**，**SSD 缺行补读减少 28.57%**。
- **中文与技术文档（`notes/*.md`）**：
  - 预热 18 个文件（56,982 token），仅占缓存容量 **19.7%**（412,314 行）；
  - 评测 8 个未见文档（35,452 token）：冷启动命中率 **52.62%** $\rightarrow$ 预热后 **61.90%**，**SSD 缺行补读减少 19.58%**。

#### 待深入验证的核心问题（价值评估）
- 命中率提升 10%–16% 后，在**已启用内置 SSD 缓存**的 Splash 1.9.1 上，端到端 Decode 耗时（`stage_ms` 与 `tok/s`）实际能省多少毫秒？如果 `stage_ms` 在内置盘上本身只有几毫秒，该优化的真实端到端收益有多大？

#### 体积与带宽可行性（基于本机数据）
根据 [2026-12-24-atomic-v6.md](2026-12-24-atomic-v6.md) 的静态核算，Qwen4-35B-A3B 共 40 层（30 层 GDN + 10 层 QSA 稀疏注意力）：
- **GDN 递推状态体积恒定**：30 层 × 32 个值头 × `128 × 128`（约 15.7M 元素，FP16/BF16 下约 **31.5 MB**，FP32 下约 **62.9 MB**），加上短卷积历史依然在几十 MB 量级，**不随上下文长度线性增长**。
- **整体状态量级**：在 8,192 上下文（NVFP4 KV）下，单步读写涉及的 GDN 状态 + 短卷积历史 + QSA KV + 稀疏索引总计仅约 **64–81 MB**。
- **恢复延迟估算**：相比重新 Prefill 数千至数万 token 动辄数秒的耗时（如 [2026-12-24-splash-ab.md](2026-12-24-splash-ab.md) 中长输入首 token 延迟达 `1.6s–6.2s`），从 Mac mini 内置 SSD 加载几十到上百 MB 的状态快照仅需 **十毫秒级**，与记忆前缀长度解耦。

#### 业界引擎现状与核心难点
1. **为什么混合架构的 Prefix Cache 比纯 Transformer 难**：
   - 纯 Transformer 的 KV Cache 可以按 token 块任意切片、回退（rewind）；
   - GDN 递推状态是**顺序覆盖更新**的，无法从单个终态直接“倒带”到中间某一步。如果在多轮 Agent 工具调用中只保存了末尾状态，一旦历史分支回退或某段前缀微调，未落盘的中间位置就会缓存失效、被迫重算。
2. **主流引擎的演进参考**：
   - **SGLang（RadixAttention + HiCache）**：将线性注意力/SSM 状态池与 KV 页绑定到 Radix 树节点上；**HiCache** 进一步采用 **L1（GPU 显存）→ L2（主机 RAM）→ L3（本地 NVMe SSD / Mooncake）** 三级异步卸载与预取。
   - **vLLM / LMCache**：通过统一块哈希协调混合缓存组，并将冷前缀异步落盘到磁盘或分布式存储（LMCache）。
   - **llama.cpp**：通过 `--checkpoint-every-nb` 在服务槽位中按间隔保存检查点，避免多轮 Agent 回退时重算整段上下文。
3. **对 `ollupi` + Splash 的启示**：
   - **断点对齐**：Agent 侧本就将 `System Rules + 长期记忆` 固定在最前排，只需在**“静态记忆前缀结束边界”**保存一份状态快照（即固定锚点），不需要保存每一个中间 token 的状态。
   - **多项目“记忆卡带”**：为不同项目/Agent 角色各自保存一份静态前缀的 `GDN + QSA + 卷积历史` 快照文件到内置 SSD，切换项目或重启服务后直接恢复，实现近零 TTFT 的热切换。

#### 同类项目与类似思路（2026 调研）
1. **单机状态文件热插拔：`RWKV` 生态（`stateswap` / `RWKV-PEFT` / `ai00`）**：
   - 将纯递推隐状态保存为独立 `.state` 文件，按请求热挂载不同人格或长期记忆；**甚至结合 `State-Tuning`（冻结权重只微调初始状态 `S0`）**，用“外挂状态文件”完全替代部分微调。
2. **本地 C++ 引擎会话持久化：`llama.cpp`（`llama_state_seq_save_file` / `--checkpoint-every-nb`）**：
   - 原生支持把混杂了 Attention KV 与 Gated DeltaNet / Mamba 递推状态、卷积历史的槽位完整序列化到磁盘，并记录 `pos_min` 对齐位置索引，实现冷启动/切槽恢复。
3. **高并发服务端分层卸载：`vLLM` + `LMCache` / `SGLang HiCache` / `Marconi`**：
   - **vLLM (`--mamba-cache-mode align` + `--enable-mamba-shared-prefix-checkpoint`) + LMCache**：把混合模型分成“Attention 块组”与“线性注意力状态组”，按固定块网格对齐保存检查点，并用 ARC 策略卸载到本地 SSD。
   - **SGLang (RadixAttention + HiCache)**：把线性注意力状态直接挂到 Radix 树节点上，通过 L1(显存) → L2(RAM) → L3(SSD) 分级缓存。
   - **Marconi**：专门针对混合 SSM-Attention 模型的显存/容量特点设计前缀缓存淘汰与分配策略。
4. **离线“记忆卡带”思路：`Cartridges`（Stanford Hazy Research）**：
   - 在空闲时间通过自学习把长文档/代码库蒸馏压缩成极小、固定尺寸的缓存状态（像游戏卡带一样随时插拔进推理引擎）。

---

### 2. 方向二：Agent 任务局部性 ↔ PLE / MoE 缓存与预取协同

#### 现有痛点基线（来自本机实测）
根据 [2026-12-24-ple.md](2026-12-24-ple.md) 与 [2026-12-24-ssd-cache.md](2026-12-24-ssd-cache.md)：
- **PLE 磁盘与内存特性**：PLE（`per_layer_token_embd.weight`）约 11.92 GiB（1.6 亿行 × 80 字节）。内置 SSD 4 KiB 随机读中位数为 **71.10 µs**（外置盘为 472.56 µs）。
- **行缓存与重复读问题**：`SparseRowStore` 为固定 160 MiB（约 209 万行）的通用 LRU；Decode 阶段由于 `adoptPrefetch=false`，实测有 **24.76%–27.19%** 的读取次数未贡献新缓存行（预读未落入缓存时被 `stage` 重复补读）。

#### 业界趋势与可落地协同点
1. **PLE 领域/项目级热行预热（PLE Warming）**
   - **原理优势**：如 [2026-12-24-ple.md](2026-12-24-ple.md) 第 1 节所述，第 2 层 PLE 的 16 个行号完全由最近 2-gram / 3-gram 的 token ID **确定性哈希**算出（`CPU/Metal` 端直接计算，不依赖模型前向推理）。
   - **Agent 协同**：Agent 在处理特定代码库、特定工具集或特定语言（如中文/Python/Metal）时，词组 2-gram / 3-gram 分布高度集中。在 Agent 空闲或切换工作区时，可直接扫描当前项目高频文件/工具 Schema，离线计算出高频行号并预热进 `SparseRowStore`（或固定保留一小块“领域常驻区”不被一次性长文本冲刷）。
2. **Decode 预读去重与草稿协同**
   - 按 [2026-12-24-ple.md](2026-12-24-ple.md) 第 5 节的建议：先做 A/B 剥离测试验证 `startVerifyReads` 预读的真实收益，再让当前轮先读未预读行、复查重合行，减少 25%+ 的冗余 SSD 读取。
3. **任务感知的 MoE 专家局部性**
   - 业界（如预测性专家预取与分层专家缓存）利用 **时间局部性**（连续生成同一主题/代码段时专家高度重叠）和 **层间局部性**，将专家分为“全局高频常驻”与“任务局部动态替换”。
   - 在 32 GiB 统一内存紧平衡下（主分片 21.08 GiB），Agent 请求可附带轻量任务标签（如 `coding` / `tool_call` / `chat`），辅助引擎在专家预算内优先保留当前任务簇的高频专家，降低缺页率。

---

## 下一步建议实验（二选一或并行推进）

1. **实验 A（混合态快照调研）**：检查 Splash 源码中 `Runtime.cpp` / `Qwen4ExpTarget.cpp` 的前缀缓存与 GDN 状态管理结构，确认单个会话的 `GDN + 卷积 + QSA KV` 导出/导入接口可行性。
2. **实验 B（PLE 预热与局部性验证）**：基于 `ollupi-model` 现有 Python 脚本，统计真实 `ollupi` 对话/编码日志中的 2-gram / 3-gram 行号集中度（多少百分比的唯一行能覆盖 80% 的 PLE 请求），评估“领域 PLE 预热”的理论命中率上限。

