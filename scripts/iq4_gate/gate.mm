#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal/abi/QuantFormat.h"
#include "metal/abi/QuantTables.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

constexpr unsigned K = 2048, N = 4096, reps = 12;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
void check(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "Failed: %s\n", what); exit(1); }
}
float unbf(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
uint16_t bf(float x) {
    auto bits = std::bit_cast<uint32_t>(x);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Independent reference from the original GGUF bytes, before any repacking.
uint16_t dot(const uint8_t *raw, const uint16_t *x) {
    float total = 0;
    for (unsigned b = 0; b < 8; ++b, raw += 136) {
        _Float16 d;
        memcpy(&d, raw, 2);
        for (unsigned j = 0; j < 8; ++j) {
            int lo = (raw[4+j/2] >> (4*(j%2))) & 15;
            int hi = (raw[2+j/4] >> (2*(j%4))) & 3;
            float scale = float(d) * (lo + 16*hi - 32);
            float sum = 0;
            for (unsigned e = 0; e < 32; ++e) {
                int idx = (raw[8 + 16*j + e%16] >> (4*(e/16))) & 15;
                float w = float(_Float16(scale*kIQ4NLValues[idx]));
                sum += w * unbf(x[b*256+j*32+e]);
            }
            total += sum;
        }
    }
    return bf(total);
}

int main(int argc, char **argv) { @autoreleasepool {
    check(argc == 6, "gate_file gate_offset up_file up_offset seed");
    auto gpu = MTLCreateSystemDefaultDevice();
    auto queue = [gpu newCommandQueue];
    NSError *error = nil;
    auto lib = [gpu newLibraryWithURL:[NSURL fileURLWithPath:@"gate.metallib"] error:&error];
    check(lib && queue, error.localizedDescription.UTF8String);
    auto buffer = [&](unsigned bytes) {
        Buffer b = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(b != nil, "buffer");
        memset(b.contents, 0, bytes);
        return b;
    };
    auto x = buffer(2*K*2), codes = buffer(2*N*1024), meta = buffer(2*N*64), out = buffer(3*2*N*2);
    auto X = (uint16_t *)x.contents;
    auto Y = (uint16_t *)out.contents;
    unsigned seed = atoi(argv[5]);
    std::mt19937 random(seed);
    for (unsigned i=0; i<2*K; ++i) X[i] = bf((int(random()%2049)-1024)/1024.f);
    std::vector<uint16_t> reference(4*N);
    std::vector<uint8_t> raw(512*1088);
    fprintf(stderr, "%s seed=%u experts", gpu.name.UTF8String, seed);
    for (int part=0; part<2; ++part) {
        auto f = fopen(argv[1+2*part], "rb");
        check(f, "opening GGUF");
        auto start = strtoull(argv[2+2*part], nullptr, 10);
        for (unsigned a=0; a<8; ++a) {
            unsigned expert = (seed+31*a)%256;
            if (!part) fprintf(stderr, " %u", expert);
            check(!fseeko(f, start + expert*raw.size(), SEEK_SET) &&
                  fread(raw.data(), 1, raw.size(), f)==raw.size(), "reading expert");
            for (unsigned c=0; c<512; ++c) {
                unsigned col = part*N + a*512 + c;
                auto row = raw.data() + c*1088;
                for (unsigned r=0; r<2; ++r)
                    reference[col*2+r] = dot(row, X+r*K);
                for (unsigned b=0; b<8; ++b) {
                    auto blk = row + b*136;
                    unsigned tile = col/64, lane = col%64;
                    memcpy((uint8_t *)meta.contents + ((tile*8+b)*64+lane)*8, blk, 8);
                    for (unsigned j=0; j<8; ++j) {
                        auto dst = (uint8_t *)codes.contents + ((tile*64+b*8+j)*64+lane)*16;
                        for (unsigned e=0; e<32; ++e) {
                            unsigned slot = quant_slot(e);
                            unsigned q = (blk[8+16*j+e%16] >> (4*(e/16))) & 15;
                            dst[slot/2] |= q << (4*(slot%2));
                        }
                    }
                }
            }
        }
        fclose(f);
    }
    fprintf(stderr, "\n");
    auto pipeline = [&](NSString *name, bool inspect) {
        NSError *err = nil;
        auto fc = [MTLFunctionConstantValues new];
        [fc setConstantValue:&inspect type:MTLDataTypeBool atIndex:0];
        auto fn = [name isEqualToString:@"check_pairs"] ? [lib newFunctionWithName:name] :
            [lib newFunctionWithName:name constantValues:fc error:&err];
        check(fn != nil, err.localizedDescription.UTF8String);
        auto p = [gpu newComputePipelineStateWithFunction:fn error:&err];
        check(p && p.threadExecutionWidth == 32, err.localizedDescription.UTF8String);
        return p;
    };
    auto submit = [&](Pipeline p, unsigned rows, unsigned n) {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:p];
        [enc setBuffer:out offset:0 atIndex:0];
        if (rows) {
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:codes offset:0 atIndex:1];
            [enc setBuffer:meta offset:0 atIndex:2];
            [enc setBuffer:out offset:0 atIndex:3];
            [enc setBytes:&rows length:sizeof(rows) atIndex:4];
        }
        for (unsigned i=0; i<n; ++i)
            [enc dispatchThreadgroups:MTLSizeMake(rows ? N/32 : 1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted, cmd.error.localizedDescription.UTF8String);
        return (cmd.GPUEndTime - cmd.GPUStartTime)*1e6/n;
    };
    memset(Y, 255, out.length);
    submit(pipeline(@"check_pairs", false), 0, 1);
    for (int i=0; i<512; ++i) check(!Y[i], "pair mismatch");
    NSString *names[] = {@"stock", @"copy", @"direct"};
    Pipeline fast[3], debug[3];
    for (int m=0; m<3; ++m) {
        fast[m] = pipeline(names[m], false);
        debug[m] = pipeline(names[m], true);
    }
    puts("rows,round,order,stock,copy,direct");
    for (unsigned rows : {1u, 2u}) {
        unsigned size = rows*N;
        std::vector<uint16_t> base(size*3);
        for (int m=0; m<3; ++m) {
            memset(Y, 255, out.length);
            submit(debug[m], rows, 1);
            for (unsigned i=0; i<size*3; ++i) check(std::isfinite(unbf(Y[i])), "nonfinite output");
            if (!m) std::copy_n(Y, size*3, base.begin());
            check(std::equal(base.begin(), base.end(), Y), "BF16 mismatch");
            for (unsigned col=0; col<2*N; ++col)
                for (unsigned r=0; r<rows; ++r)
                    check(Y[size + col/N*size + r*N + col%N] == reference[col*2+r], "GGUF CPU dot mismatch");
            memset(Y, 255, out.length);
            submit(fast[m], rows, reps);
            check(std::equal(base.begin(), base.begin()+size, Y), "timed variant mismatch");
        }
        fprintf(stderr, "rows=%u OK pairs=256 CPU projections=%u GPU outputs=%u repeats=%u\n", rows, 2*size, size, reps);
        // Equal counts in each position. Randomize the order of complete triples.
        std::vector<std::string> orders;
        for (int i=0; i<5; ++i)
            for (auto order : {"012","021","102","120","201","210"}) orders.push_back(order);
        std::shuffle(orders.begin(), orders.end(), random);
        unsigned round=0;
        for (const auto &order : orders) { @autoreleasepool {
            double us[3];
            for (char letter : order) {
                int m = letter-'0';
                us[m] = submit(fast[m], rows, reps);
                check(us[m]>0 && std::isfinite(us[m]), "timer");
                check(std::equal(base.begin(), base.begin()+size, Y), "timed result");
            }
            printf("%u,%u,%s,%.6f,%.6f,%.6f\n", rows, round++, order.c_str(), us[0],us[1],us[2]);
            usleep(12000);
        }}
    }
} }
