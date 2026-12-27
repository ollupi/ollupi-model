# 内存触顶下的 Cache Thrashing 分析与 Pin + Bypass 流式读取优化

> 日期：2026-12-26  
> 现象来源：本地 Splash 1.9.1 运行 Qwen4-35B-A3B（AD-IQ4_XS，128K context，NVFP4 KV，单并发 `--max-concurrent-requests 1`）

## 1. 现场日志与根因

在重启清缓存后，向累积了 **89,199 tokens** 历史的长对话发送 `hey` 时，客户端长时间卡在「思考中」（`curl /v1/models` 亦超时无响应）：

```text
18:48:48 Routed experts stream from their files: 9612 slots for 10240 experts (93%) in 16670 MiB (floor 17210 MiB, 100% of its slots)
18:48:48 Long requests keep their KV on the SSD cache: 131072 tokens ... hot block cache 371 MiB ... history staging in 2 buffers
18:56:07 Started · request 1 · input 89,199 · cached 0 · reuse ended: nothing matched · thinking on
18:56:07 Memory: optional claim of request 1 needs 19.8 MiB, 1 state buffers: short (0.0 MiB now, 0.0 later)
19:04:25 Memory: growth available; resource wait cleared
19:04:26 Memory: growth paused; waiting=0; suspended=0
...（每秒反复在 available ↔ paused 之间抖动）
```

核心问题不是“长对话不能发短消息”，而是三重条件叠加：
1. **冷启动全量 prefill（`cached 0`）**：重启后 KV cache 归零，必须重新 prefill 全部 89,199 tokens。
2. **内存触顶引发 thrashing**：35B 专家常驻区（93% = 16,670 MiB，且标注 `gives none back`）与 89K KV cache 竞争同一块统一内存，可用余量归零（`short: 0.0 MiB`），每秒触发 `growth paused ↔ available` 抖动和 SSD 溢写。
3. **单并发队列阻塞**：`--max-concurrent-requests 1` 导致后续短消息完全排在该 89K 冷请求之后。

## 2. 问题本质：整块扇入扇出的乒乓淘汰

当工作集超出物理内存哪怕 **5%–10%** 时，传统的整块替换 / LRU 淘汰会出现典型 thrashing：

```text
加载矩阵 A → 驱逐矩阵 B → 下一步需要 B → 驱逐矩阵 C → 下一步需要 C → 驱逐矩阵 A
```

结果是命中率骤降、SSD 带宽全浪费在无效换入换出上。

## 3. 优化方向：Pin + Streaming Bypass（热集钉死 + 冷集直读绕过）

在 Apple Silicon 统一内存架构上，GPU 无法绕过 DRAM 直接对 NVMe 颗粒做矩阵乘，工程上最接近“冷数据直接从 SSD 读”的最优形态是：

1. **热集钉死（Pinned Working Set）**
   - 将放得下的高频 routed experts / 热 KV blocks（如 ~85%–90%）固定钉在统一内存中，**不参与淘汰**。
   - 保护驻留热集的命中率不因冷扫描/偶发冷专家而被洗掉。

2. **冷集直读绕过（Streaming Bypass / Fixed Staging Buffer）**
   - 放不进内存的尾部矩阵 / 冷专家（如剩余 7%–15%），**不写入主缓存、不触发驱逐**。
   - 仅复用 **1–2 块固定大小的轻量 staging buffer** 从 SSD 流式读入，计算完毕原地覆盖丢弃。

3. **异步双缓冲预取（Double Buffering）**
   - 在 GPU 计算当前 chunk/layer 的同时，后台 I/O 线程预取下一块冷数据到另一块 staging buffer，把 SSD 读取延迟隐藏在计算之后。

4. **给预算留安全水位 & 降低长会话冷启成本**
   - 不要让 `expert-memory auto` 的 `floor` 把所有余量吃光（否则 KV 增长和短时 state buffer 直接 `short`）。
   - 对比 `growth` 阈值，避免 1Hz 级别的 `available ↔ paused` 振荡（可加 hysteresis / 冷却窗口）。
   - 对超长对话支持 **KV prefix 持久化复用** 或更积极的上下文摘要压缩，避免重启后出现 `cached 0` 的 89K 冷 prefill。

## 4. 后续可验证的实验项

- [ ] 在 `splash` 中核查 expert store 与 KV hot block cache 的 eviction 策略是否支持 bypass（冷专家不驱逐热槽位）。
- [ ] 在 32 GiB M6 上对比：
  - `93% experts pinned`（余量贴零） vs `80–85% experts pinned + 2x staging bypass`
  - 重点观测 `89K cold prefill` 耗时、`growth paused` 触发次数、SSD read/write 放大比。
- [ ] 为 `growth available ↔ paused` 增加迟滞窗口（hysteresis），消除每秒抖动。
