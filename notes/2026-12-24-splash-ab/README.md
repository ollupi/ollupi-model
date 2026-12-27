# Splash 1.9.1 本机 PR 对照的复现方法

2026-12-24，Mac mini M6，Apple11，12 核 GPU，32 GiB，macOS 27.2.1，Apple clang 21.0.0。所有原版和实验版均独立构建。未覆盖正式二进制。PR 版本见 [heads.txt](heads.txt)。原版固定为 `4250b8664936b2cfb21d556bea517c9dfe1961a8`。选择器、Kernel 与 HTTP 分开验证。

## 准备

在 ollupi-model 目录运行。以下示例使用已经安装的 Splash Python、已解析的本地模型、独立的临时目录。若上游重写 PR 历史，提交号检查会阻止使用不一致的版本。运行外部改动前先审查 diff。脚本拒绝与 9931 并行加载模型。

```bash
root=$PWD
out=$root/notes/2026-12-24-splash-ab
work=$(mktemp -d)
model_root=/Volumes/yiming/AI-Models
py=$model_root/runtime/splash-1.9.1-arm64-macos26/python/bin/python3
model=$model_root/cache/splash-1.9.1-atomic-v6/models/.resolved/6e506a5b08800ce6598b092ce80ca8fa8282e78e79e931b12bb34aa6b30fc32a
sha=4250b8664936b2cfb21d556bea517c9dfe1961a8
git clone --shared --no-checkout ../splash "$work/base"
git -C "$work/base" checkout --detach "$sha"
make -C "$work/base" -j6
while read -r pr head; do
  git -C "$work/base" fetch --no-tags https://github.com/incoai/splash.git "refs/pull/$pr/head" || break
  test "$(git -C "$work/base" rev-parse FETCH_HEAD)" = "$head" || break
  git -C "$work/base" diff "$sha...$head" > "$work/$pr.patch"
  cp -cpR "$work/base" "$work/$pr"
  git -C "$work/$pr" apply "$work/$pr.patch" || break
done < "$out/heads.txt"
for pr in 1441 1459 1445 1438; do make -C "$work/$pr" -j6 || break; done
cp -cpR "$work/1445" "$work/matrix"
git -C "$work/matrix" apply "$root/patches/splash-1.9.1-pr1445-gguf-matrix.patch"
make -C "$work/matrix" -j2
for name in single trace; do
  cp -cpR "$work/base" "$work/$name"
  git -C "$work/$name" apply "$root/patches/splash-1.9.1-m6-$name.patch"
  make -C "$work/$name" -j2 || break
done
```

## 真实请求

每次用全新进程、独立临时数据目录、19938 端口、真实外置盘模型、单请求、NVFP4 KV、128K、DFlash2、自动验证行数、温度 0、关闭思考。每次启动都运行 Splash 自带预热。短文本请求的模板、构造长文本和跟进对话见 [splash_pr_ab.py](../../scripts/splash_pr_ab.py)。只保留生成文本哈希和性能数据。未使用日常用户消息。

```bash
sample_run() {
  python3 -B scripts/splash_pr_ab.py "$work/$1" "$py" "$model" "$work/$2" --mode "$3" --repeats 3 --steady "$4"
}
sample_run base baseline full 0
sample_run 1441 run-1441 full 0
sample_run 1459 run-1459 full 0
for name in 1445 1438; do sample_run "$name" "run-$name" decode 8; done
sample_run base run-base full 8
```

- `warmup` 是预热请求，`copy-0` 和 `code-0` 是各任务首次运行。保留在原始文件中，不计入重复测试中位数。copy 复制数字，code 生成区间合并代码，均限制为 128 个输出 token。每个版本先交替重复 3 对，部分版本再交替运行 8 对 hotcopy、hotcode。
- long 是三组不同的 2,000 多 token 的输入。initial 生成 192 token，follow 追问首个数字。其中 follow-1 先修改之前回复的末尾。没有真实工具调用。
- 速度采用 Splash 请求指标 stream_tokens_per_second，分母为首次输出到完成的时间，分子不含首批 token。TTFT 和 wall_ms 在 HTTP 客户端用单调时钟记录。缓存命中来自 matched_tokens。不同请求类型不混合求平均。
- 每轮提议数为总提议数除以轮数，接受率按总接受数除以总提议数，按 [#1430](https://github.com/incoai/splash/pull/1430) 计算每轮产出为 1 加上总接受数除以轮数。末尾截断会使这个数与实际发给客户端的 token 数除以轮数有差异。
- `*_read_bytes` 是 Splash 的 streamed_experts 计数器增量，不能当成物理 SSD 总读取量。`*_gpu_ms` 是 model_timing 的区间差值，可能包括命令等待。CPU、SSD、GPU 可能重叠，三者没有相加。
- verify-rows auto 会自适应，温度 0 也可能输出不同，见 [serve_options.py](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/server/serve_options.py#L1269-L1286)。逐请求检查输出哈希、结束原因和输入输出长度。哈希不同的请求不作为等价工作量提速证据。即使哈希相同，验证轮数和读盘也可能不同。

## Metal 对照

```bash
make -C "$work/base" -j3 build/engine-tests/gguf-projection-benchmark build/engine-tests/qwen4-kernels
for name in base 1445 matrix matrix 1445 base; do
  GGUF_PROJECTION_CASES='matrix S1,matrix S2' "$work/base/build/engine-tests/gguf-projection-benchmark" \
    "$work/$name/build/splash.metallib" q80 256 8192 low 40 rows=4,8,16
done
make -C "$work/1459" -j3 build/engine-tests/gdn-metal build/engine-tests/gdn-decode
"$work/1459/build/engine-tests/gdn-metal" "$work/1459/build/splash.metallib"
```

使用上游合成权重和输入，GPU 实测。S1 不拆分，S2 拆两份，星号为选择器默认方案。只看同一进程内同一行的 S1 和 S2，另列 +apart 是额外调度低维激活，S16 由前缀过滤顺带保留。首轮有编译并发，单独存档。不要把不同进程间的微小差异归为优化。

[BF16 结果](bf16.csv)取自 Qwen4 的 hyperLowTest，固定随机种子 19。采样逻辑见 [sample.patch](sample.patch)。将其应用到临时的 base，重新构建 qwen4-kernels，在各自空目录内分别以三套 metallib 运行 bitwise，比较 sample-行数-分块数 的字节。采集时仅调用 hyperLowTest。#1445 和移植版也另跑了未加采样的完整 bitwise。

[诊断记录](diagnostic-19g.jsonl)用 trace 版本、19 GiB 预算、6,684 个专家槽位。只保留完成的两个请求，第三个在人工停止诊断时中断。按日志中的请求边界分组，排除启动预热，结果见 [dispatch-counts.txt](dispatch-counts.txt)。它统计 CPU 侧矩阵编码次数，未用来推断每个 Kernel 耗时。

## 同进程交替测试

[实验补丁](../../patches/splash-1.9.1-m6-paired.patch)直接应用在原版上，集成 #1438 的两个分支和本地不拆分方案。只用于隔离测试。调度开关是进程全局的，单请求顺序执行。测试过程在 CPU 上计数，所有模式执行同一套计数逻辑。

```bash
cp -cpR "$work/base" "$work/paired"
git -C "$work/paired" apply "$root/patches/splash-1.9.1-m6-paired.patch"
make -C "$work/paired" -j4
sample_run paired run-paired decode 33
python3 scripts/splash_pr_paired.py "$work/run-paired" "$work"
```

前 9 条铺好缓存。随后每组依次运行 4 个模式，每种模式都先复制数字再生成代码。0 为原版，1 为不拆分，2 为 #1438，3 为两者同时启用。每四组的顺序为 0132、2310、1203、3021。整套再运行一遍，共 8 组 64 条。末尾额外 2 条使最后一个计量请求的计数可从下次 submit 读出，均排除。每一组内用对应的原版作对照。匹配要求输入 token 数、命中数、输出 token 数、结束原因和输出哈希相同，另列验证轮数也相同的子集。配对变化百分比先算每对候选速度除以原版速度减一，再取中位数。

s1 和 s2 是 8192 → 256 Decode Matrix 路径编码计数，zero 和 one 分别是 SsdReaders::run 收到的空任务和单任务次数。计数覆盖整个请求间隔，包括输入处理。对照程序只依赖上一轮请求已经完成。它不应当安装为服务。

## 汇总

下列命令针对存档结果。每个 JSONL 对应一个全新进程。baseline 为首轮原版，run-base 为末轮原版，hotcopy 和 hotcode 的参考哈希来自末轮原版。每个任务的中位数含全部成功请求，不会静默删除不同输出。matched 是与参考一致的次数，compared 是有对应参考记录的条数。需要控制验证轮数时以同进程配对表为准。

```bash
python3 scripts/splash_pr_summary.py "$out/baseline.jsonl" \
  "$out"/run-{1441,1459,1445,1438,base}.jsonl > "$work/summary.csv"
```

## 排除一次没有改变最终分块数的实验

[错误条件](excluded/single-wrong-epilogue.patch)只改 LinearEpilogue::None。Qwen4ExpTarget::addMix 先调用无 epilogue 的 plan 判断降维是否能融合低维激活，若能融合则[重新按 HyperLow 生成实际下发的 plan](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4ExpTarget.cpp#L202-L206)。第一版[计数](excluded/wrong-epilogue-counters.txt)显示 mode=1 后的 previous_s1 仍为零。隔离进程的 25 条和中止的配对试验均放入 excluded，未计入结论。新版本仅在 HyperLow 生效，并由配对程序逐条校验实际使用的分块数。临时服务在编译或其他测试并发时曾因内存保护停止或重试。日常 9931 端口未用于测试。
