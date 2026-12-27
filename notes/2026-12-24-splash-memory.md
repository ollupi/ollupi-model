# Qwen4 持续生成时，哪些数据还要读 SSD？

2026-12-24，Mac mini M6，32 GiB。日常 9931 服务，Splash 1.9.1，AtomicChat v6 AD-IQ4_XS，DFlash2 和视觉开启，128K，自动内存预算。只读观察正在处理的请求，未重启、预热或另发推理请求。

[15:51:34 快照](2026-12-24-splash-memory/start.json) · [15:51:58 快照](2026-12-24-splash-memory/end.json) · [本机 GGUF 张量清单](2026-12-24-atomic-v6/tensors.json)

## 跟着一个位置看

```text
token ID
  ↓ 普通 Embedding 查表                         在内存
  ↓ 进入 40 层
  ├─ 第 2 层 PLE 根据最近的 token 组合查大表    查行缓存，缺行才从外置盘补
  ├─ GDN 或 Attention 的权重                    在内存
  ├─ MoE 路由器、共享专家                       在内存
  └─ 每层选出的 8 个路由专家                    查专家槽位，缺专家才补
  ↓ 输出头                                      在内存
下一个 token
```

图中按数据依赖展示，实际会提前发起读请求。DFlash2 可以一次验证多个位置。

## 统一内存

末次快照 Splash 报告 Metal 当前分配 **22.36 GiB**。这里的常驻指权重已加载、引擎会跨请求保留的缓冲区。macOS 的物理页驻留、文件缓存和整个进程的内存占用需要另行观察。服务设置了 600 秒空闲释放，采样时权重仍在。

| 内容 | 本次配置或分配 | 保留方式 |
|---|---:|---|
| 主模型其余权重和相关缓冲 | 约 2.85 GiB | 普通 Embedding、输出头、4 条残差流的门控、归一化、30 层 GDN 和 10 层 Attention 的参数、路由器、共享专家、PLE 投影与卷积 |
| DFlash2 草稿权重 | 387.39 MiB | 随服务加载 |
| 视觉权重 | 860.16 MiB | 随服务加载，采样时视觉计算工作区为 0 |
| 路由专家存储 | 16.81 GiB | 其中 16.28 GiB 放专家，540 MiB 用于中转，另有索引等。容量固定，内容轮换 |
| PLE 行缓存及工作区 | 216.27 MiB | 最多 2,097,152 行，已缓存 336,358 行，尚无淘汰 |
| KV 页池 / 状态池 | 341.25 / 181.56 MiB | 动态分配，含可复用空间，随上下文及历史变化 |

主模型一项用计划的 target_weights_bytes 减去专家存储 cap_bytes 推得，采样时专家下限和上限相同。表中混合了计划容量和实际分配，还有 Prefill、Decode 工作区等未列出，不能相加来计算 Metal 总量。

## 外置盘和内置盘各做什么

- **外置盘 yiming 的两片 GGUF** 保留完整权重。路由专家按层、专家 ID 查槽位，缺失时读入 Gate、Up、Down 并重排。相同规格的层共享槽位，优先留住 Decode 常用专家。9,612 / 10,240 个专家在槽内，余下 628 个的身份会变。按两种槽位大小和层数推算，全部容纳还需约 1.06 GiB 纯槽位空间，未计重配后的中转区变化。
- **同一组 GGUF 里的 PLE 表** 名为 `per_layer_token_embd.weight`，共 160,003,584 行，每行量化后 80 字节，共 11.92 GiB。第 2 层对二元、三元 token 组合各取 8 行。引擎先去重再查缓存，可以提前读。表很大，每次只用很小一部分。
- **内置盘临时目录** 存运行时生成的历史缓存。末次快照有 691.25 MiB 状态和 22 MiB KV 副本，合计 713.25 MiB。KV 复制 64 次，活跃 KV 溢出和 KV 恢复均为 0，历史状态有 2 次磁盘命中。这些文件随运行变化，未启用持久化。

## 这段 Decode 发生了什么

两次快照均为 22 个请求已提交、21 个完成、1 个活跃。期间 Prefill 输入及耗时增量均为 0，生成 152 个 token。

| 计数器增量 | 观察结果 |
|---|---|
| 路由专家 | 分层、每批去重后访问 43,732 次，24 次未命中，命中率 99.945% |
| PLE 行 | 63 轮共请求 8,064 行，轮内去重后 3,720 行，命中 1,684 行，补读 2,036 行。57 轮发生补读 |
| 专家文件读取 | 230.91 MiB，包含预读，部分完成的预读也计字节 |
| PLE 文件读取 | 216,480 字节，等于按需 2,036 行和预读 670 行乘以 80 字节 |
| 内置盘历史缓存 | 读写计数均无变化 |

本段命中率只对应这一段工作负载。自启动累计 Decode 专家命中率 99.94%，PLE 行命中率 57.17%。上述读取量来自 Splash 文件读取计数，未测物理 SSD 流量。预读可与 GPU 重叠，缺行次数也无法直接换算成停顿时间。下一步可分别对照 PLE 补读等待和专家预读开销，比较预热后的平均生成速度。

## 源码入口

对应本机发布版本提交 `4250b866`。快照取自本机 /status，保留计数与配置，省略请求内容。

- [Qwen4 加载顺序](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Exp.cpp#L222-L280) 和 [共享与路由专家](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/QwenTargetLoader.cpp#L80-L117)
- [专家槽位和淘汰](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/ExpertStore.cpp#L576-L612) 和 [预读字节计数](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/ExpertStore.cpp#L903-L924)
- [PLE 行缓存](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/SparseRowStore.cpp#L370-L495) 和 [引擎内存统计](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/engine/RuntimeResources.mm#L1676-L1707)
