#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal/abi/Gguf.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using Buffer=id<MTLBuffer>;
using Pipe=id<MTLComputePipelineState>;
using U=uint32_t;
constexpr U N=12288,K=2048,blocks=N*K/32,warps=N/32*8;
void check(bool ok,const char* msg) {
    if(!ok) {fprintf(stderr,"FAIL %s\n",msg); exit(1);}
}
Buffer buffer(id<MTLDevice> gpu, size_t n) {
    Buffer b=[gpu newBufferWithLength:n options:MTLResourceStorageModeShared];
    check(b!=nil,"allocation");
    return b;
}
struct Layer {
    Buffer q,m,tiled,indices,dict,lut,offsets,stream,input,output;
    std::vector<uint16_t> reference[2];
    void init(id<MTLDevice> gpu, FILE* file, off_t offset) {
        q=buffer(gpu,N*K); m=buffer(gpu,blocks*2);
        tiled=buffer(gpu,blocks*2);
        indices=buffer(gpu,warps*320); dict=buffer(gpu,2048);
        lut=buffer(gpu,4096*4); offsets=buffer(gpu,warps*4);
        input=buffer(gpu,2*K*2); output=buffer(gpu,warps*32*4);
        auto Q=(uint8_t*)q.contents;
        auto M=(uint16_t*)m.contents;
        auto D=(uint16_t*)dict.contents;
        auto I=(uint8_t*)indices.contents;
        auto T=(U*)lut.contents;
        auto O=(U*)offsets.contents;
        U hist[256]={},nscale=0;
        uint16_t ids[65536]={};
        check(!fseeko(file,offset,SEEK_SET),"seek");
        std::vector<uint8_t> tile(64*64*34);
        for(U t=0;t<N/64;++t) {
            check(fread(tile.data(),1,tile.size(),file)==tile.size(),"GGUF read");
            for(U c=0;c<64;++c) for(U g=0;g<64;++g) {
                auto p=tile.data()+(c*64+g)*34;
                U b=(t*64+g)*64+c;
                M[b]=p[0]|(p[1]<<8);
                if(!ids[M[b]]) {
                    check(nscale<1024,"scale dictionary overflow");
                    D[nscale]=M[b];
                    ids[M[b]]=++nscale;
                }
                for(U e=0;e<32;++e) {
                    Q[32*b+quant_slot(e)]=p[2+e];
                    ++hist[p[2+e]];
                }
            }
        }
        // A per-layer 12-bit rANS table. Nonzero frequencies for every observed code.
        U freq[256],start[256],sum=0;
        for(U i=0;i<256;++i) {
            freq[i]=std::max(U(hist[i]!=0),U(std::round(hist[i]*4096./(K*N))));
            sum+=freq[i];
        }
        while(sum!=4096) {
            int sign=sum<4096?1:-1;
            int best=-1;
            double score=-1e20;
            for(int i=0;i<256;++i) if(hist[i] && (sign>0 || freq[i]>1)) {
                double s=sign*(hist[i]*4096./(K*N)-freq[i]);
                if(s>score) {score=s;best=i;}
            }
            check(best!=-1,"frequency correction");
            freq[best]+=sign; sum+=sign;
        }
        sum=0;
        for(U i=0;i<256;++i) {
            start[i]=sum;
            for(U j=0;j<freq[i];++j) T[sum++]=(freq[i]<<20)|(start[i]<<8)|i;
        }
        std::vector<uint16_t> packed;
        packed.reserve(N*K/2);
        for(U w=0;w<warps;++w) {
            U x[32], base=(w/16*64+w%8*8)*64+(w/8%2)*32;
            for(U lane=0;lane<32;++lane) {
                x[lane]=65536;
                uint16_t hi=0;
                for(U g=0;g<8;++g) {
                    ((uint16_t*)tiled.contents)[(w*32+lane)*8+g]=M[base+g*64+lane];
                    U id=ids[M[base+g*64+lane]]-1;
                    I[w*320+lane*8+g]=id&255;
                    hi|=(id>>8)<<(g*2);
                }
                memcpy(I+w*320+256+lane*2,&hi,2);
            }
            O[w]=U(packed.size()/2);
            packed.resize(packed.size()+64);
            auto pos=packed.size();
            for(int j=255;j>=0;--j) {
                const uint8_t *src=Q+(base+(j/32)*64)*32+j%32;
                for(int l=31;l>=0;--l) {
                    U c=src[l*32], f=freq[c], v=x[l];
                    if(v>=(f<<20)) {packed.push_back(v&65535);v>>=16;}
                    x[l]=(v/f)*4096+(v%f)+start[c];
                }
            }
            memcpy(packed.data()+pos-64,x,128);
            std::reverse(packed.begin()+pos,packed.end());
            while(packed.size()%8) packed.push_back(0);
        }
        stream=buffer(gpu,packed.size()*2);
        memcpy(stream.contents,packed.data(),stream.length);
        fprintf(stderr,"offset=%lld scales=%u raw=%lu packed=%lu ans=%lu bytes\n",
            (long long)offset,nscale,q.length+m.length,q.length+indices.length+dict.length,
            stream.length+offsets.length+lut.length+indices.length+dict.length);
    }
};

int main(int argc, char** argv) { @autoreleasepool {
    check(argc==9,"file off0 off1 off2 seed cycles reps control");
    bool control=atoi(argv[8]);
    auto gpu=MTLCreateSystemDefaultDevice();
    auto queue=[gpu newCommandQueue];
    NSError *err=nil;
    auto lib=[gpu newLibraryWithURL:[NSURL fileURLWithPath:@"gdn.metallib"] error:&err];
    check(lib && queue,err.localizedDescription.UTF8String);
    auto pipeline=[&](NSString* name,bool stock) {
        NSError *error=nil;
        auto fc=[MTLFunctionConstantValues new];
        U fmt=GGUF_FMT_Q80;
        for(U k=0;k<3;++k) [fc setConstantValue:&fmt type:MTLDataTypeUInt atIndex:k];
        auto fn=stock?[lib newFunctionWithName:name constantValues:fc error:&error]:[lib newFunctionWithName:name];
        check(fn!=nil,error.localizedDescription.UTF8String);
        auto p=[gpu newComputePipelineStateWithFunction:fn error:&error];
        check(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=256,error.localizedDescription.UTF8String);
        return p;
    };
    U seed=atoi(argv[5]), cycles=atoi(argv[6]), reps=atoi(argv[7]);
    check(cycles && reps,"counts");
    std::mt19937 rng(seed);
    fprintf(stderr,"GPU=%s seed=%u cycles=%u reps=%u\n",gpu.name.UTF8String,seed,cycles,reps);
    Pipe modes[2][2][4];
    NSString* names[]={@"stock",@"fixed",@"packed",control?@"tiled":@"ans"};
    for(U fp=0;fp<2;++fp) for(U r=0;r<2;++r) for(U m=0;m<4;++m)
        modes[fp][r][m]=pipeline(m?[NSString stringWithFormat:@"%@%u%@",names[m],r+1,fp?@"f":@""]
                                  :(fp?@"gguf_column_a_f32":@"gguf_column_a"),!m);
    auto verify=pipeline(@"verify",false);
    Layer layers[3];
    FILE *file=fopen(argv[1],"rb");
    check(file!=nullptr,"model open");
    for(U i=0;i<3;++i) layers[i].init(gpu,file,strtoll(argv[i+2],nullptr,10));
    fclose(file);
    auto dispatch=[&](U mode,U rows,Pipe pipeline,U repeats) {
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        GgufColumnParams p{rows,K,N,0,GGUF_FMT_Q80,1};
        for(U j=0;j<repeats;++j) for(auto &l:layers) {
            auto bind=[&](U k,Buffer b){[enc setBuffer:b offset:0 atIndex:k];};
            bool tiled=control && mode==3 && pipeline!=verify;
            bind(0,l.input); bind(1,mode==3 && !tiled?l.stream:l.q); bind(4,l.output);
            if(!mode) {
                bind(2,l.q);bind(3,l.m);bind(5,l.lut);bind(6,l.offsets);
                [enc setBytes:&p length:sizeof(p) atIndex:7];
            } else {
                bind(2,tiled?l.tiled:(mode==1?l.m:l.indices));bind(3,l.dict);
                bind(5,l.lut);bind(6,l.offsets);bind(7,l.m);bind(8,l.q);
            }
            [enc dispatchThreadgroups:MTLSizeMake(N/32,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.localizedDescription.UTF8String);
        return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6/(3*repeats);
    };
    auto clear=[&](){for(auto &l:layers) memset(l.output.contents,255,l.output.length);};
    clear();dispatch(3,1,verify,1);
    for(auto &l:layers) for(U j=0;j<warps*32;++j)
        check(((U*)l.output.contents)[j]==0,"decoded scale/code/state mismatch");
    fprintf(stderr,"verified %u codes and %u scales on GPU\n",3*N*K,3*blocks);
    for(U trial=0;trial<3;++trial) {
        for(auto &l:layers) for(U i=0;i<2*K;++i) {
            float a=(int(rng()%2049)-1024)/1024.f;
            if(!trial) a=i%257==0 ? -1.f : 0.f;
            if(trial==1) a=std::ldexp(a,int(rng()%17)-8);
            U bits=std::bit_cast<U>(a);
            ((uint16_t*)l.input.contents)[i]=(bits+32767+((bits>>16)&1))>>16;
        }
        for(U rows:{1u,2u}) for(U fp:{1u,0u}) { @autoreleasepool {
            std::vector<U> ref[3];
            U bytes=N*rows*(fp?4:2);
            for(U mode=0;mode<4;++mode) {
                clear();dispatch(mode,rows,modes[fp][rows-1][mode],1);
                for(U i=0;i<3;++i) {
                    auto &l=layers[i];
                    if(!mode) {
                        auto a=(U*)l.output.contents;
                        ref[i].assign(a,a+bytes/4);
                        for(U j=0;j<N*rows;++j) {
                            U bits=fp?a[j]:U(((uint16_t*)a)[j])<<16;
                            check(std::isfinite(std::bit_cast<float>(bits)),"nonfinite");
                        }
                        if(!fp) l.reference[rows-1].assign((uint16_t*)a,(uint16_t*)a+N*rows);
                    } else check(!memcmp(ref[i].data(),l.output.contents,bytes),"output mismatch");
                }
            }
        }}
    }
    fprintf(stderr,"FP32 and BF16 match in all modes, 3 inputs x 3 layers x (1+2) rows x %u columns\n",N);
    puts("ready");fflush(stdout);
    check(getchar()!=EOF,"timing signal");
    puts(control?"rows,round,order,stock,fixed,packed,tiled":"rows,round,order,stock,fixed,packed,ans");
    for(U rows:{1u,2u}) {
        auto measure=[&](U mode) {
            clear();
            double us=dispatch(mode,rows,modes[0][rows-1][mode],reps);
            check(us>0 && std::isfinite(us),"timer");
            for(auto &l:layers) check(!memcmp(l.reference[rows-1].data(),l.output.contents,N*rows*2),"timed mismatch");
            return us;
        };
        for(U w=0;w<2;++w) for(U mode=0;mode<4;++mode) measure(mode);
        std::vector<std::string> orders;
        for(U i=0;i<cycles;++i) {
            std::string order="0123";
            do {orders.push_back(order);} while(std::next_permutation(order.begin(),order.end()));
        }
        std::shuffle(orders.begin(),orders.end(),rng);
        U round=0;
        for(auto order:orders) { @autoreleasepool {
            double times[4];
            for(char x:order) times[x-'0']=measure(x-'0');
            printf("%u,%u,%s,%.6f,%.6f,%.6f,%.6f\n",rows,round++,order.c_str(),times[0],times[1],times[2],times[3]);
            fflush(stdout);
            if(!control) usleep(4000);
        }}
    }
} }
