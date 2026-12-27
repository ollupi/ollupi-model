#include <metal_stdlib>
using namespace metal;

// 只记录程序能观察的逻辑编号。这里没有物理核心编号。
kernel void gate512(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y       [[buffer(2)]],
    device uint4* ids     [[buffer(3)]],
    uint col   [[thread_position_in_grid]],
    uint group [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint simd  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    float sum = 0.0f;
    for (uint k = 0; k < 2048; ++k)
        sum += X[k] * W[k * 512 + col];
    Y[col] = sum;
    ids[col] = uint4(group, local, simd, lane);
}
