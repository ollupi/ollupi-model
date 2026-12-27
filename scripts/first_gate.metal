#include <metal_stdlib>
using namespace metal;

// X[1,4] × W[4,4] → Y[1,4]。CPU 恰好派发 4 个线程，W 按行存放。
kernel void gate4(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    uint col              [[thread_position_in_grid]])
{
    float sum = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        sum += X[k] * W[k * 4 + col];
    }
    Y[col] = sum;
}
