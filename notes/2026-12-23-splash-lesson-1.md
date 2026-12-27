# 第一课复盘 · 288 行输入，为什么能少一次 GPU 调度？

[打开交互图](2026-12-22-splash-m6/index.html) · [单层实验原始记录](2026-12-22-splash-m6.md) · [路由与补齐实验](2026-12-22-moe.md)

**这节课改的是 Splash 选择内核的条件。** 在 12 核 M6 上，特定 MoE 预填充的 257–341 行原来分两次调度专家投影。我们让这段范围也能选用 Splash 已有的合并内核。先看常驻专家的例子，再看为什么日常服务可能完全用不到这项改动。

## 1　沿着一个 token 走一遍

假设这一层收到 288 行，每行是一个 token 的 2,048 维隐藏向量。路由器为每行从 256 个专家中选 8 个，此外还有共享专家。288 行产生 2,304 条路由，另有 288 条共享路径。2,304 是选中次数，同一个专家可以被多行选中。

GPU 把选中同一专家的行编成组。假设某个专家收到 n 行，下面按行向量写出这个专家要做的事。为了看清形状，省去量化存储布局。

```text
X [n × 2048] ─┬─ × W_gate [2048 × 512] → 激活 ─┐
              └─ × W_up   [2048 × 512] ────────┴─ 逐元素相乘 → H [n × 512]

H [n × 512] ──── × W_down [512 × 2048] ────────→ Y [n × 2048]
```

每行的结果随后按原 token 归位，按权重汇总，再与残差合并。路由器决定“交给哪个专家”，专家内部的 Gate 决定“哪些中间特征通过”。两者容易混淆。

为什么分组值得研究？在更早的 32 行合成实验中，同样 256 条路由，随机分布平均触及 163.2 个专家，集中分布只触及 45.4 个。前者的默认单层耗时约为后者的 3.27 倍。每个专家分到的行数会影响矩阵块能填多满。不能为了提速随意改模型的路由。

## 2　三个矩阵，为什么只少一次调度？

**Kernel** 是 GPU 运行的程序。**Dispatch** 是安排这个程序运行一次。一次 Dispatch 会分出很多 **Threadgroup**，每个线程组由一批协作的线程组成，负责其中一部分工作。

288 行常驻专家基准的 Gate 和 Up 原本就一起算。两版安排如下，方括号各代表一次调度。

```text
原版    [打分] [选专家] [分组] [Gate + Up] [Down] [汇总]    6 次
实验版  [打分] [选专家] [分组] [Gate + Up → Down] [汇总]    5 次
```

打开交互图，点「看交接」。A、B 代表两个行块。A 的 512 维中间结果已经齐了，B 还有几组没做完。分开调度时，A 要等第二次调度。合并后，A 的 Down 线程组有机会趁 B 还在计算时开工。依赖仍然存在，A 必须等自己的输入齐备。

在本例的 Matrix 路径里，一个行块有 512 ÷ 32 = 16 组 Gate/Up 列块，常规 Down 有 2,048 ÷ 64 = 32 个列块。合并内核用计数器和标记交接。Down 线程组只轮询有限次，放弃的列块由最后到达的 Gate/Up 线程组接手。中间结果仍要读写，计数和同步也有成本。少一次 Dispatch 不保证一定更快，也不意味着少提交一次命令缓冲区。

## 3　从源码看 256、341 和 342

[官方仓库](https://github.com/incoai/splash) · [组织 fork](https://github.com/ollupi/splash) · [第一课基线](https://github.com/incoai/splash/tree/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd) · [本地补丁](../patches/splash-1.9.0-m6-moe.patch)

本机把 splash 与 ollupi-model 放在同一目录。前者管理引擎源码，后者管理复现实验的脚本、数据和笔记。第一课只在本地分支 `lesson/01-m6-moe` 提交了补丁，main 保持原样。从 ollupi-model 目录执行下列只读命令即可看到全部改动。

```sh
git -C ../splash diff 1.9.0 lesson/01-m6-moe -- runtime/ops
```

按下面顺序阅读。链接固定在上游 1.9.0，新增字段看本地差异。

1. [KernelCalibration.hpp](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/KernelCalibration.hpp#L1072-L1080) 给设备设置参数。本地补丁仅对 12 核 Apple M6 设置新增字段为 341，其他设备保持零。
2. [KernelSelection.cpp · selectMoe](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/KernelSelection.cpp#L756-L783) 根据设备、形状、阶段和行数选计划。M8、M32 描述行块大小，Matrix 描述计算方式，Wide 让每组连续处理多个 Down 列块，Chained 控制两段投影能否放在一次调度。它们属于不同选择维度。
3. [MoE.cpp · groupParams](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/MoE.cpp#L296-L309) 再检查这层权重的加载方式。[addExperts](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/MoE.cpp#L214-L250) 决定发出一次还是两次投影调度。
4. [moe_gguf.metal](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/metal/kernels/shared/moe_gguf.metal#L443-L533) 才是 GPU 上完成交接的代码。这次没有改动它。

为什么先停在 341？对本例形状，原版通过 `floor(9 × M / 32) × 32` 粗略估算常规 Down 的线程组数。到 12 × 256 = 3,072 组时开始考虑 Wide。341 行估算为 3,040 组，342 行正好 3,072 组。这个估算没有按专家分别补齐，不能当作实际发出去的线程组数。

| 常驻专家输入 | 原版 | 补丁版 | 这个点能回答什么 |
|---|---|---|---|
| 256 行 | 合并 | 合并 | 重复计时有多大波动 |
| 257、288、320、341 行 | 分开 | 合并 | 延长合并范围是否有收益 |
| 342 行 | 分开，Wide | 分开，Wide | 原有 Wide 分支是否保持原样 |

## 4　为什么 342 行有两个结果？

第一次配对实验在 342 行测到 0.12% 的降幅。两边都是 Wide，这个差值可以观察计时波动。后面的三路实验在同一行数强制比较 Chained 与 Wide，前者耗时低 1.93%。**改动是否生效和强制换方案是否更快，是两个问题。**

- [首轮](2026-12-22-splash-m6/ab.csv)和[复测](2026-12-22-splash-m6/repeat.csv)中，改动范围的四个采样点每轮共 864 对，配对耗时降幅中位数为 1.98% 和 2.16%。单看首轮 288 行，216 对中 160 对更快，配对节省中位数约 105 μs。输入、路由编号、BF16 输出逐字节一致。
- [三路对照](2026-12-22-splash-m6/width.csv)在 2,048 行时，本机三种量化组合等权统计，合并比 Wide 耗时低 3.48%。换成 [IQ2_XXS / IQ3_XXS](2026-12-22-splash-m6/grid.csv) 后，合并反而高 1.13%，[复测](2026-12-22-splash-m6/grid-repeat.csv)高 1.26%。341 是本次补丁的范围边界，性能交叉点还受格式和负载影响。

以上是 M6 的真实 Metal 单层计时，使用合成权重与常驻专家。对照代码见[配对验证](../scripts/splash_m6_ab.inc)和[三路验证](../scripts/splash_m6_width.inc)。本次复盘只重算已有记录。

## 5　最后一次切换

在图中选 288 行，再点「按需加载」。计时消失了。原因就在下面这一行。

```cpp
plan.configuration().chainedPasses && !weights.stream && !trellis
```

对于按需加载层，运行时要区分已经驻留的专家和本轮加载的专家。即使本批全部命中，只要这层的 `weights.stream` 非空，合并条件仍不成立。不能用常驻专家的收益预测日常服务的 token/s。

**自测**　288 行、12 核 M6、输入形状全部匹配，为什么仍可能看不到合并内核？回答时依次说明选择器给出的计划、运行时的权重检查和最终调度。能自己沿这条链找到原因，就掌握了第一课最重要的源码阅读方法。
