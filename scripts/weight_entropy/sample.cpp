// CPU size/round-trip probe, no changes to the inference engine.
#include "format.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <zstd.h>
using Bytes=std::vector<Byte>;
constexpr unsigned SCALE=4096, LOW=1u<<23, LANES=32;

void check(bool yes) {
    if (!yes) throw std::runtime_error("round-trip failure");
}

// Byte rANS. A single stream interleaves 32 independent states.
// Each frame carries its own 12-bit probability model in uint16 counts.
Bytes encode(const Bytes& codes, int symbols) {
    std::array<unsigned,256> count{}, freq{}, start{};
    for (Byte c:codes) ++count[c];

    unsigned sum=0;
    for (int i=0;i<symbols;++i) {
        freq[i]=count[i] ? std::max(1u,unsigned(uint64_t(count[i])*SCALE/codes.size())) : 0;
        sum+=freq[i];
    }
    // Fill residual slots proportionally to the fractional remainders.
    if (sum<SCALE) {
        std::vector<int> order;
        for (int i=0;i<symbols;++i) if(count[i]) order.push_back(i);
        auto remainder=[&](int i){return int64_t(count[i])*SCALE-int64_t(freq[i])*int64_t(codes.size());};
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return remainder(a)>remainder(b);});
        for (unsigned j=0;j<SCALE-sum;++j) ++freq[order.at(j)];
    }
    while (sum>SCALE) {
        auto largest=std::max_element(freq.begin(),freq.end())-freq.begin();
        --freq[largest];
        --sum;
    }
    for(int i=1;i<symbols;++i) start[i]=start[i-1]+freq[i-1];
    Bytes out;
    for(int i=0;i<symbols;++i) {
        out.push_back(freq[i]&255);
        out.push_back(freq[i]>>8);
    }
    unsigned x[LANES];
    std::fill_n(x,LANES,LOW);
    for(size_t j=codes.size();j--;) {
        unsigned c=codes[j], f=freq[c];
        unsigned& v=x[j%LANES];
        while(v>=((LOW/SCALE)<<8)*f) {
            out.push_back(v&255);
            v>>=8;
        }
        v=(v/f)*SCALE+(v%f)+start[c];
    }
    for(unsigned v:x) for(int i=0;i<4;++i) out.push_back((v>>(8*i))&255);
    return out;
}

Bytes decode(const Bytes& src, int symbols, size_t n) {
    size_t end=src.size()-4*LANES;
    unsigned x[LANES]={}, freq[256], start[256], sum=0;
    for(unsigned j=0;j<LANES*4;++j) x[j/4]|=unsigned(src[end+j])<<(8*(j%4));
    Byte lut[SCALE];
    for(int i=0;i<symbols;++i) {
        freq[i]=src[2*i]+256*src[2*i+1];
        start[i]=sum;
        check(sum+freq[i]<=SCALE);
        std::fill_n(lut+sum,freq[i],i);
        sum+=freq[i];
    }
    check(sum==SCALE);
    Bytes codes(n);
    for(size_t j=0;j<n;++j) {
        unsigned& v=x[j%LANES];
        unsigned slot=v%SCALE, c=lut[slot];
        codes[j]=c;
        v=freq[c]*(v/SCALE)+slot-start[c];
        while(v<LOW) {
            check(end>size_t(2*symbols));
            v=(v<<8)|src[--end];
        }
    }
    check(end==size_t(2*symbols));
    for(unsigned v:x) check(v==LOW);
    return codes;
}

size_t zsize(const Bytes& raw) {
    Bytes z(ZSTD_compressBound(raw.size())), restored(raw.size());
    size_t n=ZSTD_compress(z.data(),z.size(),raw.data(),raw.size(),3);
    check(!ZSTD_isError(n));
    check(ZSTD_decompress(restored.data(),raw.size(),z.data(),n)==raw.size() && restored==raw);
    return n;
}

struct Sizes {size_t rans, split;};
Sizes probe(const Bytes& raw, Format f) {
    const size_t blocks=raw.size()/f.block;
    Bytes meta, codes;
    codes.reserve(blocks*f.weights);
    for (size_t b=0;b<blocks;++b) {
        auto p=raw.data()+b*f.block;
        meta.insert(meta.end(),p,p+f.meta);
        unpack(p,f,[&](Byte c){codes.push_back(c);});
    }
    auto stream=encode(codes,1<<f.bits);
    auto decoded=decode(stream,1<<f.bits,codes.size());
    Bytes restored(raw.size());
    for(size_t b=0;b<blocks;++b) {
        auto dst=restored.data()+b*f.block;
        auto src=decoded.data()+b*f.weights;
        std::memcpy(dst,meta.data()+b*f.meta,f.meta);
        dst+=f.meta;
        if(f.bits==8) std::memcpy(dst,src,32);
        else for(int j=0;j<f.weights/2;++j) {
            const int a=src[2*j], c=src[2*j+1];
            if(f.bits==5) dst[j%32]|=((a>>4)|((c>>4)<<1))<<(2*(j/32));
            dst[(f.bits==5?32:0)+j]=(a&15)|((c&15)<<4);
        }
    }
    check(restored==raw);
    // A reversible layout transform groups matching scale bytes. Each
    // substream independently selects the shortest verified representation.
    Bytes lanes(meta.size()), packed;
    packed.reserve(raw.size()-meta.size());
    for(size_t b=0;b<blocks;++b) {
        for(int k=0;k<f.meta;++k) lanes[k*blocks+b]=meta[b*f.meta+k];
        const Byte *p=raw.data()+b*f.block;
        packed.insert(packed.end(),p+f.meta,p+f.block);
    }
    for(size_t b=0;b<blocks;++b) {
        for(int k=0;k<f.meta;++k) check(lanes[k*blocks+b]==raw[b*f.block+k]);
        check(std::memcmp(packed.data()+b*(f.block-f.meta),
                          raw.data()+b*f.block+f.meta,f.block-f.meta)==0);
    }
    // 4 bytes for metadata length and codec flags. The frame index carries
    // the payload length via the next offset, plus raw fallback and padding bits.
    size_t split=4+std::min(zsize(lanes),lanes.size())
                  +std::min({stream.size(),zsize(packed),packed.size()});
    return {stream.size()+meta.size(),split};
}

int main(int argc,char **argv) {
    if(argc!=2) return 1;
    int fd=std::stoi(argv[1]),kind;
    uint64_t offset,size;
    while(std::cin>>offset>>size>>kind) {
        Format f=format(kind);
        if(!f.bits) {std::cout<<"{}\n"; continue;}
        // Stratify over each tensor. Include an index (byte offset + raw flag)
        // per independently readable frame and align each payload to 16 bytes.
        size_t frame=(65536/f.block)*f.block;
        size_t available=std::max<size_t>(1,size/frame);
        size_t chunks=std::min<size_t>(available,8+size/(8<<20));
        size_t bytes=0,ans=0,zstd=0,split=0;
        for(size_t i=0;i<chunks;++i) {
            size_t index=(2*i+1)*available/(2*chunks);
            Bytes raw(std::min<size_t>(frame,size));
            read_range(fd,raw.data(),raw.size(),offset+frame*index);
            // 64-bit offset accommodates the 12.8 GB embedding table.
            auto stored=[&](size_t n){return 8+((std::min(n,raw.size())+15)/16)*16;};
            zstd+=stored(zsize(raw));
            auto sizes=probe(raw,f);
            ans+=stored(sizes.rans);
            split+=stored(sizes.split);
            bytes+=raw.size();
        }
        std::cout<<"{\"frames\":"<<chunks<<",\"sample\":"<<bytes<<",\"zstd\":"<<zstd
                 <<",\"rans\":"<<ans<<",\"split\":"<<split<<"}\n";
    }
}
