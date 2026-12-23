# Splash 哪些优化值得带到 SGLang 的 W7900D 单卡赛

2026-12-22 · 方向二赛前研究 · 未在比赛镜像或 AMD GPU 上跑分

**第一天先查两条路径。** 如果量化专家确实走 Triton 分组 INT4，优先测小批量 MoE 的分块大小。若走其他后端，或专家计算已调好，先测 Qwen4 各层反复执行的残差合并和归一化。后者在 SGLang 里已经融合，两个切换阈值的参考设备是 MI355X。两条路径都可以先用现有算子做对照，不需要移植 Metal。

[赛规第四至九节](https://zero-to-sglang.datawhale.cc/ch/hackathon/rules.html)规定，每队实用一张 W7900D 48GB，1 月 11 日至 15 日开发。方向二需使用统一镜像和原样的 Qwen4-35B Q4 权重。隐藏请求由 `bench_serving` 测吞吐和延迟，`sgl-eval` 测 GSM8K 与 MMLU 共 1,000 题。精度下降 2 个点扣一半，下降 5 个点扣完。参数和计分换算待开赛教学公布。以下优先级是试验顺序，不能预报排名。

## 核对范围

对照 [Splash 1.9.0](https://github.com/incoai/splash/tree/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd) 与 [SGLang 735c833](https://github.com/sgl-project/sglang/tree/735c833f3c03259f3edc4dd4b4611e286df912dc)，下文链接固定到所读源码。公开 [Qwen4-35B-A3B 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)给出的文本模型是 40 层、256 个路由专家、每 token 选 8 个，隐藏维 2,048，4 条残差流，低秩维 256。只有第 2 层使用 PLE（逐层嵌入）。[配置映射](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/configs/qwen4_exp.py#L189-L224)把公开架构名映射到 `Qwen4ExpForConditionalGeneration`。比赛权重的具体封装、激活精度和后端要看实机。

| 观察到的现象 | 第一项对照 | 何时放弃 |
|---|---|---|
| MoE 占主要时间，日志出现默认配置 | 保留 16 行分块，按实际 token 行数调上、下投影 | 运行时没走被调的 kernel，或正确结果数与端到端指标没有改善 |
| 每层都出现许多短的残差计算 | 在 W7900D 上重测融合切换点 | 对应分支没执行、分数无增益或数值漂移 |
| 长输入插入时，已有请求的输出明显停顿 | 优先扫静态预填充分块，再按解码压力选档 | 单一档已覆盖负载，或首字、吞吐损失更大 |
| 混合长度请求引发显存尖峰 | 核对 PLE 短卷积是否按最长请求补齐 | 已用变长路径，或补齐量小 |
| 多个请求共享长前缀却重复执行预填充 | 在已有状态追踪机制上提前选共享分支点 | 隐藏负载未知，独立请求有回退时不默认开 |

## 1. MoE 先核对默认值，再缩小搜索空间

[Splash 的 selectMoe](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/KernelSelection.cpp#L756-L800)同时读硬件校准参数、执行阶段、行数和专家数。在其中一个分支，路由总数不超过专家数时选小块。另有路径把两次专家投影串起来，或[跳过输入重排](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/MoE.cpp#L296-L326)。可迁移的判断是**先用实际路由工作量选候选，再按硬件测量**。Metal 的块大小没有直接对应的 AMD 最优值。

按公开配置，M 行 token 会产生 8M 个路由。M=32 时平均每个专家仅 1 行，实际分布还受热点专家影响。这里 M 是进入该次算子的 token 行数，可能包含图填充，不能拿客户端并发数代替。建议从 profiler 取 M 的直方图及每档总耗时，再选样本。

**我在 Mac 上验证了以下两段纯 Python 逻辑。** 从固定版本中单独取出[默认配置函数](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py#L226-L304)和 [ROCm 搜索空间生成函数](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/benchmark/kernels/fused_moe_triton/common_utils.py#L241-L261)，关闭确定性特例，用 E=256、普通 `int4_w4a16`、非 Marlin、分组 128 做条件演算。只测选择逻辑，没有运行 GPU。

| 输入 | 返回的分块 M × N × K | GROUP_SIZE_M |
|---|---|---:|
| M 为 1、8、32、128、256 | 16 × 32 × 64 | 1 |
| M 为 257、1024 | 64 × 64 × 32 | 8 |

默认 ROCm 搜索生成 1,600 组，M 维仅有 32、64、128、256。[调优器](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py#L511-L531)按分组 128 过滤 K 后还剩 1,200 组，依旧不含 16。默认配置本身可能赢。扫描该版本自带的 460 份 Triton MoE 表，只有 2 份文件名含 `int4_w4a16`，均为 E=384，没有 W7900 或 gfx1100 命名的表。镜像可以另带表或覆盖目录。

**比赛时这样验证**

1. 在日志和 trace 中确认实际入口。若出现 [fused_moe_kernel_gptq_awq](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py#L1031-L1094)，再核实是 INT4 还是 INT8、分组大小、零点、实际 E 和权重布局。Q4 也可能走其他路径。若走其他后端，停止改这套 JSON。
2. 用官方原始配置作 A。B 保留 A 的候选，加 M 块 16、32、64，先固定 N、K 和其他参数，分开看解码与预填充，再小范围调整 warps、K。用实际层和路由回放核对输出。先测 1、8、32、128、256、257、1024 行，剔除真实负载没有的档位。批次很小时单独检查路由对齐和补齐成本。
3. [查表函数](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py#L328-L406)按最近 M 选表，未覆盖的档也可能受影响。上下投影要一起回放。[文件名](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py#L39-L115)里的 N 来自存储布局，INT4 打包后可能减半。以真实加载日志为准。分组形如 `[0,g]` 时，文件名不会带 block_shape，别让不同分组共用错误的表。
4. 新表放在独立的 `SGLANG_MOE_CONFIG_DIR/configs/triton_<版本>/`，保留原有其他表，重启服务确认加载，取消目录覆盖即可回滚。若开启确定性模式，先看它是否直接跳过配置表。不要为跑分擅改评测设置。

[调优器源码](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py#L611-L643)默认 TP=2，本赛用 TP=1，并让 Ray 只看到比赛分给队伍的 GPU。若读不到顶层 group_size，先核对 [PR 57529](https://github.com/sgl-project/sglang/pull/57529) 和镜像版本。若服务端与工具推导的分组不一致，先修正测量输入。社区的 [Radeon 8060S 工作](https://github.com/sgl-project/sglang/pull/46876)可参考验证流程，不能直接套用它的表。

## 2. 为 W7900D 重测 Qwen4 的残差融合

Qwen4 的多条残差流分别保存中间表示。注意力和 FFN 在读入前要混合它们，输出后再写回。把写回和下一次归一化放到同一个 GPU 操作里，能减少一次中间读写和启动开销。[Splash 的 Metal 实现](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/metal/kernels/shared/hyper_connection.metal#L27-L65)做了这种合并，并[按行数和核心数](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/ops/HyperConnection.cpp#L47-L51)改变任务划分。

[SGLang 每层两处调用](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/models/qwen4_exp.py#L1995-L2029)已经能传递预计算的归一化结果。[HIP 阈值旁的说明](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/hyperconnection.py#L29-L35)给的是 MI355X 的测量。适合比赛的工作是验证这些阈值和线程配置在另一张卡上的适用范围。

| 调度点 | 该版本的行为 | 测量方案 |
|---|---|---|
| [combine + norm](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/hyperconnection.py#L691-L712) | 满足条件且 1 至 512 行时走融合 | 对比融合与分开执行，测 1、8、32、128、256、512、513、1024 行。固定 2048 维时，比较原来的 8 warps 和 4 warps |
| [prefill mix](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/hyperconnection.py#L584-L621) | 前面分支未命中、满足形状条件且至少 2048 行时用 BLAS 加 Triton | 对比原编译路径与该路径，测 512、1024、2047、2048、4096 行。只在稳定交叉点附近细扫 |

先确认 [hc_norms 条件](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/models/qwen4_exp.py#L1968-L1984)和实际路径。比较时把下一次归一化成本计入未融合组。保留 [Triton 实现](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/kernels/ops/elementwise/hc_triton.py#L39-L120)先将合并结果舍入到 BF16、再以 FP32 做归一化的顺序。不能跨过会改写残差的 PLE 层复用旧值。先跑[现有 HIP 测试](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/test/registered/kernels/ops/elementwise/test_hc_combine_norm_hip.py)，再补分界点两侧和整模型回归。设备特例要按实际架构限制范围。

不要只设置 `SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1` 就认为生效。[这条 FlyDSL 路径](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/layers/hyperconnection.py#L247-L263)还检查 gfx95、AITER 等条件。上面建议测的是普通 HIP Triton 路径。

## 3. 单卡按解码压力调整预填充分块

[Splash 调度器](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Scheduler.cpp#L416-L425)在同优先级下用实际耗时给解码记账，[预填充占用的时间越长，后续越倾向先让解码推进](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Scheduler.cpp#L950-L976)。它还会用[剩余行数和注意力工作量](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Scheduler.cpp#L505-L511)预估时间。

SGLang 有[动态分块预测器](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/scheduler.py#L1722-L1741)，这版要求 PP 大于 1。也已有[预填充合并](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/prefill_delayer.py#L116-L159)和 [HIP tile 预算](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L379-L395)。先检查镜像有没有不同的控制器。

- 先比较镜像默认值和能通过对齐校验的 512、1024、2048、4096 token 静态分块。先固定其他参数，用一条持续输出的请求叠加长输入，观察每次插入带来的 token 间隔尖峰。再用官方负载确认是否值得做。
- 只有静态档位出现明确取舍，才在[创建 PrefillAdder 之前](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/scheduler.py#L5673-L5698)试两个档位。有队列且正在解码、近期输出间隔超过基线目标时降档，连续恢复后升档，无解码时保留大档。先用离线测得的表与已有调度统计，避免每步同步 GPU。
- 只调整本轮允许的计算量，沿用[原有分块对齐](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L169-L195)、状态槽和显存检查。给最老的预填充请求保留推进机会。若 TPOT 好转而首字、吞吐或官方总分恶化，回到最佳静态档。

## 4. PLE 短卷积主要针对显存峰值

[Splash 按序列的实际起点和长度访问卷积输入](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/metal/kernels/shared/ngram_embedding.metal#L88-L142)，序列开头从自己的历史中取值。[SGLang 的变长路径](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/models/qwen4_exp.py#L611-L646)在此快照显式检查 `is_cuda()`，[该函数](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/utils/device.py#L139-L159)和张量的 `.is_cuda` 在 ROCm 上语义不同。普通 HIP 预填充若走[补齐路径](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/models/qwen4_exp.py#L1443-L1464)，会先把每条序列扩到同一宽度。解码、目标验证各有独立路径。

按公开配置，通道数 4 × 2048。假设一次普通预填充的有效新增长度是 4096 和 15 条 64，按最长请求补齐要存 65,536 行，有效只有 5,056 行。仅 BF16 的 `padded_seq` 就是 1,024 MiB，有效行的同形数据为 79 MiB。这是张量大小推算，不代表实测峰值能下降 945 MiB。若请求没有被排进同一批，该例不成立。

**先查上游进度。** [PR 46421](https://github.com/sgl-project/sglang/pull/46421)已加入大张量拆分。[PR 49800](https://github.com/sgl-project/sglang/pull/49800)已尝试 ROCm 变长预填充，作者在 MI 系列、另一款模型上验证，指出单层优化的端到端收益有限。[PR 57988](https://github.com/sgl-project/sglang/pull/57988)还在研究激活和残差融合。后两项调研时仍开放。可以补 W7900D 验证、失败样例和特定形状调优，不重复提交相同改动。

若此处确实是瓶颈，先验证[现有 Triton 变长卷积](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/kernels/ops/mamba/qwen4_short_conv.py#L245-L393)的 dtype、布局、主状态和分支快照写回。用[上游用例](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/test/registered/kernels/ops/mamba/test_qwen4_short_conv.py#L200-L397)比较整段、拆段、零长度、占位槽、FP32 状态及下一步生成。仅删除设备判断不足以证明可用。

## 5. 从前缀匹配走到可恢复的状态

[Mac 上的实验](2026-12-22-prefix.md)里，报价表在 user 消息开头时 KV 匹配 192 个 token，实际复用为 0。独立的可信 system 表两次都复用 224/246。Splash 在[模板渲染后识别系统和工具的结束位置](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/server/frontend.py#L173-L199)，[向下对齐到页](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Engine.cpp#L978-L984)，[首轮就为它安排状态快照](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Engine.cpp#L1401-L1428)。同时到达的请求还会[核对隔离标识、实际 token、图片身份和正在生成的快照](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/engine/Engine.cpp#L987-L1048)。

SGLang 的[批内前缀检查](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/schedule_policies/planner.py#L409-L441)已经可以降低部分相似请求的优先级。[混合模型缓存](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L209-L227)也能根据完整 KV 命中位置推导分支，再由[调度器](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1513-L1542)在合适位置切分。一次 extend 只能跟踪一个这样的状态。已经有[固定 system 方案](https://github.com/sgl-project/sglang/pull/44482)和[尾部快照提案](https://github.com/sgl-project/sglang/pull/55555)。

值得验证的差异是**第一批请求到达时，能否从队列中发现尚未落入缓存的长公共前缀**。从当前调度窗口选少量同组纯文本请求，校验缓存隔离键及真实 token，计算合法对齐的公共长度。只有存在可发布的快照、等待成本小于重算成本时，才让同组后续请求短暂等候。生产请求取消、超时或状态池吃紧时立即解除等待。保留原有末尾快照条件，禁止混用不同请求的状态。先测完全独立、共享 50%、共享 90% 三类输入，对比实际复用量、重算 token 和排队时间。不要改评测输入，也不要把用户内容提升到 system 角色。

## 暂缓的工作

- **SSD 专家换入与 PLE 卸载。** [Splash 会预取 PLE 行](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/model/Qwen4Steps.cpp#L310-L330)。独立显存和 Mac 的统一内存有不同的数据搬运成本。先量权重、KV、状态池和工作区的实际占用。若权重可常驻且并发足够，保留常驻。
- **额外草稿模型和投机树。** [Splash 根据单位时间预期接受量选验证行数](https://github.com/incoai/splash/blob/5ec5eb710e54bbb0e46b0c96bffb87dfad9258bd/runtime/model/StepCosts.cpp#L391-L424)。SGLang [已有自适应配置](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/speculative/adaptive_spec_params.py#L25-L89)，但[此版 Qwen4 PLE](https://github.com/sgl-project/sglang/blob/735c833f3c03259f3edc4dd4b4611e286df912dc/python/sglang/srt/models/qwen4_exp.py#L308-L314)对 NGRAM 和多分支有约束。只有官方确认允许且镜像已有对应能力，才比较原生方案。不能自行添加或更换评测权重。

## 拿到机器后的首轮实验

在组委会分配给队伍的 GPU 环境中运行[只读检查脚本](../scripts/sglang_audit.py)。使用启动服务的同一个 Python 环境，`MODEL_DIR` 指向官方权重目录。脚本读取本地配置与源码，`--gpu` 让 PyTorch 查询可见的第 0 张卡。它不会加载模型、启动服务或修改文件。

```bash
python3 scripts/sglang_audit.py --gpu --model "${MODEL_DIR:?请设置官方模型目录}" > audit.json
```

Mac 上也能通过 `--source /path/to/sglang --device-name 'AMD Radeon PRO W7900D'` 做静态检查。空表只表示没找到对应文件名。安装包不含调优器时 `rocm_tuner_block_m` 会是 null。脚本不推断实际运行分支，后者看服务日志与 profiler。

1. **第 1 天** 原样运行官方命令，备份镜像 digest、启动日志、精度和性能原始结果。预热后分别抓低并发解码和混合负载的短 trace，按总时间选一条主线。若某段仅占关键路径 5%，即使快两倍，理想总加速也只有约 1.026 倍。
2. **第 2 至 3 天** 每次只改一项。先验证输出和状态，再做算子计时，最后回到端到端。保留原路径作开关。比较固定负载下输出 token/s、首 token 时间、每输出 token 时间、P95 token 间隔、有效完成数、总输出量、显存峰值和回退次数。
3. **第 4 至 5 天** 同一权重与请求集，等量预热，基线和候选交替跑至少三对，记录每轮结果和波动。若收益小于波动，保留基线。按官方 preset 复测精度，最后在断网环境从统一镜像重建。赛前脚本和参考 PR 如实列为已有工作，赛期只提交可复现的新增贡献。
