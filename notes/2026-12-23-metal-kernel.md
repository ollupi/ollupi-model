# 第一个 Metal Kernel · 一个线程算一列

[逐步看四个线程](2026-12-23-decode/input.html) · [GPU 代码](../scripts/first_gate.metal) · [CPU 启动程序](../scripts/first_gate.mm)

先打开 GPU 代码。Metal 是 Apple 提供的 GPU 编程接口。这里写的 Kernel 是 GPU 上的计算函数，用 Metal Shading Language 编写。程序员写一个线程的工作，CPU 端设置一共派发多少个线程。

## 把 CPU 代码的外层循环交给 GPU

```cpp
for (int col = 0; col < 4; ++col) {
    float sum = 0;
    for (int k = 0; k < 4; ++k)
        sum += X[k] * W[k * 4 + col];
    Y[col] = sum;
}
```

四列的运算互相独立。去掉外层循环，把循环变量 col 换成 Metal 给出的一维网格位置，就得到 [gate4](../scripts/first_gate.metal)。内层 k 循环仍由每个线程自己完成。

```text
X = [2, 3, 4, 5]         col = 0    1    2    3
                               ↓    ↓    ↓    ↓
                         W = [ 1    2    3    4 ]
                             [ 5    6    7    8 ]
                             [ 9   10   11   12 ]
                             [13   14   15   16 ]
                               ↓    ↓    ↓    ↓
                         Y = [118  132  146  160]
```

线程 1 从 W 的下标 1、5、9、13 取出 2、6、10、14。它的 sum 依次是 4、22、62、132，最后写入 Y[1]。四个线程读取同一行 X，只有各自的 sum 是私有的，每个输出也只有一个写入者。这段计算不需要线程组屏障。

### 谁决定运行几个线程？

CPU 端调用 `dispatchThreads`，网格尺寸和线程组尺寸都是 (4, 1, 1)。这次 Dispatch 调用一个 Kernel，启动一个 Threadgroup，含 4 个逻辑线程。线程编号来自 `[[thread_position_in_grid]]`。本例精确派发四个线程，若改为更大的网格，需要先做列范围检查。

`[[buffer(0)]]`、`[[buffer(1)]]`、`[[buffer(2)]]` 对应 CPU 绑定的 X、W、Y。四个线程共用这些缓冲区。`device` 指明缓冲区所在的地址空间，`const` 表示通过该指针只读。CPU 编码并提交命令，等待完成后读取结果。这里为了看清一次计算才同步等待。

## 在 ollupi-model 根目录运行

```sh
work=$(mktemp -d)
xcrun clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal scripts/first_gate.mm -o "$work/gate"
"$work/gate"
```

这是手写的 FP32 小矩阵，W 按行存放。Splash 真实的 Gate 是 2048 × 512，还有量化权重布局和分组。小例子仅验证线程分工及数值，不能用来衡量 Qwen4 速度。

本机运行结果如下。SIMD 宽度为 32，示例只派发 4 个有效线程。

```text
Apple M6 | SIMD width 32 | 1 threadgroup x 4 threads
Y[0]  GPU=118  CPU=118
Y[1]  GPU=132  CPU=132
Y[2]  GPU=146  CPU=146
Y[3]  GPU=160  CPU=160
PASS
```

## 512 个线程如何分到 M6 的 12 个核心？

[切换线程组大小，追踪线程 173](2026-12-23-metal-kernel/index.html) · [Metal Kernel](../scripts/gate512.metal) · [CPU 端](../scripts/gate512.mm) · [原始记录](2026-12-23-metal-kernel/ids.csv) · [核对结果](2026-12-23-metal-kernel/checks.txt)

2026-12-23，本机 Apple M6，12 核 GPU。把前面的例子放大到 X[1 × 2048] 乘 W[2048 × 512]。用合成小整数填充 FP32 张量，点积及中间和可以精确表示。一次只测一个 Gate 的线程分工，不计时。每个线程负责一个输出列，另将自己的逻辑位置写入 ids。

- **Thread** 是执行一次 Kernel 的逻辑线程。这里的编号 col 也是输出下标。
- **SIMD Group** 是一起执行指令的一组线程。本机这个 Kernel 的 `threadExecutionWidth` 为 32。Lane 是线程在 SIMD Group 内的槽位编号。
- **Threadgroup** 是开发者划分的协作范围。组内可共享 threadgroup 内存，使用组内屏障。每组内部再划分 SIMD Group，两个小组的空槽位不会跨组拼在一起。
- **GPU 核心**是实际执行这些工作的硬件。通常按一个 Threadgroup 放在一个核心上来理解，同一核心可以容纳多组。等待访存时，核心可以执行其他已就绪 SIMD Group 的指令。实际并发受寄存器、片上存储和调度等因素影响。

参阅 [Apple 的分组说明](https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups)、[SIMD 执行宽度](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth)、[Apple 对核心执行与等待的讲解](https://developer.apple.com/videos/play/tech-talks/111374/) 和 [Metal 计算内核与线程组](https://www.irurueta.com/graphics-games/metal/compute-kernels.html)。

| 每个 Threadgroup 的线程数 | Threadgroup 数 | 每组 SIMD Group 数 | 总 SIMD Group 数 | 每个 SIMD 的有效线程数 |
|---:|---:|---:|---:|---:|
| 16 | 32 | 1 | 32 | 16 |
| 32 | 16 | 1 | 16 | 32 |
| 64 | 8 | 2 | 16 | 32 |
| 128 | 4 | 4 | 16 | 32 |
| 256 | 2 | 8 | 16 | 32 |
| 512 | 1 | 16 | 16 | 32 |

六次派发的 3,072 条记录均与 CPU 结果和一维分组公式一致。报告的每组最多 1,024 个线程是该管线的派发限制，无法据此推算每个核心可驻留的线程数。分组编号由 GPU 写回，图中用已核对的一维公式展示。核心分配是示意，未采集物理核心编号、并发时间或利用率。

### 固定观察线程 173

每组 64 个线程时，组 2 覆盖 128～191。组内 SIMD 0 覆盖 128～159，SIMD 1 覆盖 160～191。因此线程 173 是第 2 组的局部线程 45，处于 SIMD 1 的槽位 13。编号从 0 起。代回去得到 `2 × 64 + 1 × 32 + 13 = 173`。改成每组 32 个线程后，编号变成 `5 × 32 + 0 × 32 + 13 = 173`。两次输出同为 130。

按上述调度模型，每组 64 个线程只提供 8 个独立的组，单次派发最多能分给 8 个核心。每组 32 个线程则有 16 个组，足以给 12 个核心都分配工作，例如 4 个核心各接两组、8 个核心各接一组。两组可以同时驻留，不代表必须分成两轮。分到任务与跑满算力也不同。这里的 512 个线程总数很少，未做哪种分组最快的结论。

**和 Splash 对照**　[Gate/Up 合并路径](https://github.com/incoai/splash/blob/4cf7fa469d84fec365f71334d30b16d7f924397b/runtime/metal/kernels/shared/moe_gguf.metal#L167-L177)每组两个 SIMD Group，一个算 Gate，另一个算 Up，同做 32 列。单个专家的单个输入分块覆盖 512 列要 16 个这样的组。它和这里每线程只算一列 Gate 的 512 线程实验分工不同。

### 复现

在 ollupi-model 根目录执行，输出 CSV 和检查日志写入临时目录。

```sh
work=$(mktemp -d)
xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal scripts/gate512.mm -o "$work/gate512"
"$work/gate512" > "$work/ids.csv" 2> "$work/checks.txt"
cat "$work/checks.txt"
```
