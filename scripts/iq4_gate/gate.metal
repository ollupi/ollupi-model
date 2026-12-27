// Isolate the column path in Splash 1.9.1 shared/moe_gguf.metal.
// Keep Splash's accumulation, BF16 rounding and the Gate -> Up barrier.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/activation.h"
#include "pairs.h"

// Only C reads the constant table inside the dot product.
// DirectIQ4 is the same format under a distinct type name (see run.py).
template <>
inline void dequant_chunk<DirectIQ4, false>(uint q, QuantCoef k, threadgroup half2 *,
                                           thread half4 &lo, thread half4 &hi) {
    const uchar4 b = as_type<uchar4>(q);
    lo = half4(half2(float2(pairs[b.x]) * k.s.x), half2(float2(pairs[b.y]) * k.s.x));
    hi = half4(half2(float2(pairs[b.z]) * k.s.y), half2(float2(pairs[b.w]) * k.s.y));
}

kernel void check_pairs(device uint *out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half2 table[256];
    quant_pair_table<FmtIQ4XS>(table, tid, 64);
    for (uint i = tid; i < 256; i += 64)
        out[i] = as_type<uint>(table[i]) ^ as_type<uint>(pairs[i]);
}

constant bool inspect [[function_constant(0)]];
template <uint Mode>
kernel void gate_up(device bfloat *x [[buffer(0)]], device uchar *codes [[buffer(1)]],
                    device uchar *meta [[buffer(2)]], device bfloat *out [[buffer(3)]],
                    constant uint &rows [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half2 table[Mode == 2 ? 1 : 256];
    threadgroup bfloat gate[GGUF_COLUMN_ROWS * 32];
    uint tid = sg * 32 + lane;
    if constexpr (Mode == 0) {
        quant_pair_table<FmtIQ4XS>(table, tid, 64);
    } else if constexpr (Mode == 1) {
        for (uint i = tid; i < 256; i += 64) table[i] = pairs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 8 experts * 512 columns per projection. SIMD 0 does Gate, SIMD 1 Up.
    constexpr uint N = 4096;
    const uint col = group * 32 + lane;
    float sums[GGUF_COLUMN_ROWS];
    using F = conditional_t<Mode == 2, DirectIQ4, FmtIQ4XS>;
    column_dot_rows<F, GGUF_COLUMN_ROWS>([&](uint r) { return x + r * 2048; },
        rows, 2048, codes, codes, meta, col + sg * N, 0, 64, table, sums);
    for (uint r = 0; r < rows; ++r) {
        if (!sg) gate[r * 32 + lane] = bfloat(sums[r]);
        if (inspect) out[(1 + sg) * rows * N + r * N + col] = bfloat(sums[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) for (uint r = 0; r < rows; ++r)
        out[r * N + col] = bfloat(float(bfloat(sums[r])) * splash_silu(float(gate[r * 32 + lane])));
}
#define ENTRY(name, mode) template [[host_name(name)]] kernel void gate_up<mode>(device bfloat *, device uchar *, device uchar *, device bfloat *, constant uint &, uint, uint, uint)
ENTRY("stock", 0);
ENTRY("copy", 1);
ENTRY("direct", 2);
