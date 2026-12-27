# M6 上的单行 Decode，哪些工作可以省掉？

沿用[上一节的假设](2026-12-23-decode.md)，Qwen4-35B-A3B UD-Q4_K_XL，40 层，权重全常驻，单请求，关闭 DFlash2，每步只有一个有效位置。保留本机秩 1 LoRA。基线是[日常构建 1.9.1-pr1419](2026-12-23-splash-version.md) 的源码 `4cf7fa4`。本文只读源码和模型数据，没有运行性能或正确性测试。

[主模型 Decode](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/Runtime.cpp#L3236-L3246) 把 `&decode` 传给名为 `addPrefill` 的共用入口，再走[每层的专家计算](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/QwenTarget.hpp#L781-L792)。所以在下面看见 `addPrefillExperts`，也要检查这条路径。

## 1. 最适合先改的一行代码，缩小路由专家 LoRA 的网格

一层选 8 个不同的专家，另有 1 个共享专家。LoRA 给原来的 Down 投影加一个小修正。这里追踪的 `lora_expert_down` 只负责那 8 个路由专家的修正。

[本机芯片分类](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/DeviceCapabilities.hpp#L9-L15) → [Apple11 使用 Quads](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/KernelCalibration.hpp#L1062-L1078) → [普通 GGUF 专家先命中 M32 分支](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/KernelSelection.cpp#L757-L788)。M32 表示一个分块最多容纳 32 行。单个 token 分到某个专家时，这块只有 1 行有效。

[网格上限](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.hpp#L313-L322)为 `min(⌊8 / 32⌋ + 256, 8) + 1 = 9` 块。[CPU 端编码](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L539-L546)的网格为 32 × 9 个线程组，每组 256 个线程。[GPU 端](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/lora.metal#L97-L130)检查行号和专家编号，越界或属于共享专家就返回。

```text
一个格子表示一个 Threadgroup，● 计算，· 检查后返回

                行 0    行 1 到 31
路由专家 A        ●      · · · … ·
路由专家 B        ●      · · · … ·
    …            …          …
路由专家 H        ●      · · · … ·
共享专家          ·      · · · … ·
```

- 原版每层 288 组，8 组计算，280 组提前返回。
- 建议先只对单行启用，把网格 X 从 32 改为 1。每层 9 组，8 组计算，1 组提前返回。40 层少派发 `(288 − 9) × 40 = 11,160` 个线程组。每层仍是一次 Dispatch，矩阵计算量不变。

```cpp
// ops/MoE.cpp，仅替换 lora_expert_down 的网格参数，未应用
{plan.rows() == 1 ? 1u : plan.tileRows(), plan.maximumTiles(), 1}, {256, 1, 1}
```

为什么单行能缩？[Top-K 选中一个专家后，会将其分数置为负无穷](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/moe.metal#L99-L119)。正常有限分数下，同一个 token 不会两次选中同一个专家。更一般的上界是 `min(rows, tileRows)`。多行验证还可以考虑按有效路由分配工作，利用 `routeRows` 定位结果，跳过标为 `~0u` 的无效行。

容易误读的地方有两个。第一，提前退出成本很低，少掉 279 组并不等于省掉相同比例的时间。第二，[主专家计算](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L174-L193)已经使用 GPU 写出的实际网格，[少行时还有专用列计算](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/moe_gguf.metal#L110-L123)。不能把这笔空组开销套在整个 MoE 上。

## 2. 最值得追的重复计算，共享专家算了两遍

[本机张量清单](2026-12-23-decode/tensors.json)里，40 层共享专家都带 Down 的 LoRA，Gate、Up 没有。适配器中这 40 对 A、B 均非全零。[加载逻辑](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/LoraAdapter.cpp#L763-L772)会为共享专家建立完整的三组投影并开启 `sharedLora`。

```text
同一行输入 X
  ├─ 分组 MoE → 8 个路由专家结果 + 共享专家结果 A
  └─ 独立共享分支 → Gate、Up、SiLU、Down 和 LoRA → 结果 B
                                    ↓
                         用 B 覆盖 A 的位置
                                    ↓
                    8 个路由结果与 B 按权重合并
```

[分组代码](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/moe.metal#L306-L368)把共享块加入常驻网格。[常驻专家执行](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L525-L546)后，[Qwen4 调用顺序](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/Qwen4ExpTarget.cpp#L375-L389)显示独立分支会再跑一遍[完整 SwiGLU](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/Linear.cpp#L547-L553)，然后[覆盖共享输出](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/lora.metal#L67-L79)。最终只合并一次。可省的是第一次生成 A 的工作。

按[本机 Q8_0 权重](2026-12-22-splash-m6.md)每 32 个数占 34 字节，三个投影分别有 2048 × 512、2048 × 512、512 × 2048 个权重。每个生成步，40 层重复涉及的矩阵规模为

```text
权重载荷   40 × 3 × 2048 × 512 × 34 / 32 = 127.5 MiB
矩阵乘加   40 × 3 × 2048 × 512 × 2       ≈ 0.252 GFLOP
```

这里按每个权重访问一次、乘加计两次运算。缓存可能接住第二次访问，分块也可能产生额外读取。127.5 MiB 不能直接当作 DRAM 节省量，更不能直接除以峰值带宽预测加速。

**建议保留 B，跳过 A。** 第一版只覆盖全常驻、单行、`sharedLora` 且 `sharedSlices == 1`。让分组阶段保留共享路由、门值、`routeRows` 和输出槽，只从普通专家的执行网格中排除共享块。同步处理 Gate/Up、Down、合并派发网格及计数器。保留独立分支的原有精度和舍入顺序。按需加载还涉及常驻块和待加载块的偏移，先走原路径。

## 3. 关闭 LoRA 也能研究的机会，简化单行分组

常规路径先[计算路由分数和 Top-K](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L579-L602)，再单独[派发分组 Kernel](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/ops/MoE.cpp#L493-L510)。[分组代码](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/moe.metal#L253-L368)要统计每个专家的行数、求前缀和、分配位置。多行时，多个 token 可能命中同一专家，这样做能让它们一起算。

单行、全常驻、整行有效时，8 个路由专家各占一行。可以试着让 Top-K 直接写出 8 个单行块和共享槽的映射，省掉单独分组。若每层都能融合，40 层少 40 次 Dispatch。需要维持专家编号、权重对应关系、合并求和顺序和计数器初始化。融合还可能增加寄存器压力，所以优先级低于前两项。

## 4. 秩 1 LoRA 还有两种不同的浪费

- 路由专家的[原始秩路径](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/LoraAdapter.cpp#L781-L796)保留 FP32 的 A、B。[计算 A 的点积](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/lora.metal#L110-L129)时，256 个线程分成 8 个 SIMD Group，秩 1 只有第 0 组做点积，另 7 组等屏障。后半段 2048 个输出通道会用到全部 8 组。可以尝试单 SIMD Group 专用版，但会减少后半段的并行度。
- 共享 Down 等普通投影按[分块规则](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/LoraAdapter.cpp#L150-L154)将秩 1 补到 [32](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/abi/Gguf.h#L34)，使用 BF16。以共享 Down 为例，数学上 `[1×512] × [512×1] → 一个数 → [1×2048]`，通用实现的中间宽度是 32。可以设计只算一个数的路径，需保留 [BF16 转换及缩放](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/model/LoraAdapter.cpp#L832-L853)和[最终累加顺序](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/lora.metal#L27-L53)。矩阵硬件可以并行处理补零项，宽度缩小 32 倍也无法推出耗时比例。

[此前的成本脚本](../scripts/decode_cost.py#L80-L85)按逻辑秩和 BF16 估算 LoRA，每项活跃权重只算一次。那份表适合理解模型规模，没有完整反映上述补齐、FP32 存储和共享专家重复执行。也不要把本文列出的数字全部加到旧表上当成实测流量。

## 如果以后验证

以同一提交、同一适配器和固定输入为基线。每次只改一处。先核对路由编号、对应权重、每层合并后 BF16 输出及最终 logits，再分别看局部 GPU 时间和稳态生成速度。单行全常驻、日常 DFlash2 多行验证、按需加载三种结果分开记录。当前没有任何加速结论。
