#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"

// One warp reads 32 columns x 256 weights. Each lane keeps its own rANS state,
// and all lanes share a stream of 16-bit refill words in consumption order.
struct Decoder {
    uint state, pos;
    device const ushort *words;
    device const uint *table;

    inline uint next() {
        uint slot = state & 4095u;
        uint entry = table[slot];
        state = (state >> 12) * (entry >> 20) + slot - ((entry >> 8) & 4095u);
        uint need = state < 65536u;
        uint index = pos + simd_prefix_exclusive_sum(need);
        pos += simd_sum(need);
        if (need) state = (state << 16) | words[index];
        return entry & 255u;
    }
};

// Original Splash layout for the 32 codes. 8 scale indices per lane:
// 8 low bytes, then 16 packed high bits. Each table entry is the original FP16.
template<ushort Mode, ushort Rows, class Out, bool Verify>
kernel void project(device const bfloat *x [[buffer(0)]],
                    device uchar *codes [[buffer(1)]],
                    device const ushort *meta [[buffer(2)]],
                    device const ushort *dict [[buffer(3)]],
                    device Out *out [[buffer(4)]],
                    device const uint *lut [[buffer(5)]],
                    device const uint *offsets [[buffer(6)]],
                    device const ushort *rawmeta [[buffer(7)]],
                    device const uchar *rawcodes [[buffer(8)]],
                    uint tile [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint N=12288, K=2048;
    const uint col=tile*32+lane, warp=tile*8+sg, first=sg*8;
    const uint base=(col/64*64+first)*64+col%64;
    threadgroup float partial[8][Rows][32];
    float sums[Rows]={};
    uint2 lo;
    ushort hi;
    ushort4 even,odd;
    if constexpr (Mode==3) {
        auto pair=((device const uint4*)meta)[warp*32+lane];
        even=as_type<ushort4>(pair.xy);
        odd=as_type<ushort4>(pair.zw);
    } else if constexpr (Mode>0) {
        lo=((device const uint2*)meta)[warp*40+lane];
        hi=meta[warp*160+128+lane];
    }
    Decoder dec;
    if constexpr (Mode==2) {
        uint off=offsets[warp];
        dec.state=((device const uint*)codes)[off+lane];
        dec.words=(device const ushort*)codes;
        dec.pos=2*(off+32);
        dec.table=lut;
    }
    uint bad=0;
#pragma clang loop unroll(disable)
    for (uint g=0; g<8; ++g) {
        uint index=base+64*g;
        ushort scale;
        if constexpr (Mode==0) scale=meta[index];
        else if constexpr (Mode==3) scale=(g<4?even:odd)[g&3];
        else {
            uint low=((g<4?lo.x:lo.y)>>(8*(g&3)))&255u;
            scale=dict[low|(((hi>>(2*g))&3u)<<8)];
        }
        FmtQ80::Payload w;
        if constexpr (Mode==2) {
            uint words[8];
#pragma unroll
            for (ushort j=0;j<8;++j) {
                uint v=0;
#pragma unroll
                for (ushort t=0;t<4;++t) v|=dec.next()<<(8*t);
                words[j]=v;
            }
            w.a=uint4(words[0],words[1],words[2],words[3]);
            w.b=uint4(words[4],words[5],words[6],words[7]);
        } else w=FmtQ80::load(codes+32*index,codes);
        if constexpr (Verify) {
            device const uint4 *p=(device const uint4*)rawcodes+2*index;
            bad |= (scale!=rawmeta[index] || any(w.a!=p[0]) || any(w.b!=p[1]));
            continue;
        }
        half4 weights[8];
#pragma unroll
        for(ushort j=0;j<4;++j) {
            uint2 pair=FmtQ80::chunk(w,j);
            weights[j]=half4(as_type<char4>(pair.x))*as_type<half>(scale);
            weights[j+4]=half4(as_type<char4>(pair.y))*as_type<half>(scale);
        }
#pragma unroll
        for(ushort r=0;r<Rows;++r) {
            auto xr=input_cast<uint4>(x+r*K+(first+g)*32);
            float dot=0;
#pragma unroll
            for(ushort j=0;j<8;++j) {
                uint4 a=xr[j/2];
                float4 v=float4(as_type<bfloat4>(j%2?a.zw:a.xy)), wv=float4(weights[j]);
                dot=dot+wv.x*v.x;
                dot=dot+wv.y*v.y;
                dot=dot+wv.z*v.z;
                dot=dot+wv.w*v.w;
            }
            sums[r]+=dot;
        }
    }
    if constexpr (Verify) {
        if constexpr (Mode==2) bad|=(dec.state!=65536u);
        out[warp*32+lane]=bad;
        return;
    }
#pragma unroll
    for (ushort r=0;r<Rows;++r) partial[sg][r][lane]=sums[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
#pragma unroll
    for (ushort r=0;r<Rows;++r) {
        float total=0;
#pragma unroll
        for(ushort s=0;s<8;++s) total+=partial[s][r][lane];
        out[r*N+col]=Out(total);
    }
}
#define ENTRY(name,m,r,t,verify) template [[host_name(name)]] kernel void project<m,r,t,verify>(device const bfloat*, device uchar*, device const ushort*, device const ushort*, device t*, device const uint*, device const uint*, device const ushort*, device const uchar*, uint,uint,uint)
#define MODES(name,m) ENTRY(name "1",m,1,bfloat,false); ENTRY(name "2",m,2,bfloat,false); ENTRY(name "1f",m,1,float,false); ENTRY(name "2f",m,2,float,false)
MODES("fixed",0);
MODES("packed",1);
MODES("ans",2);
MODES("tiled",3);
ENTRY("verify",2,1,uint,true);
