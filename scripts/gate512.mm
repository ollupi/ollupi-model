// From ollupi-model: xcrun clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation -framework Metal scripts/gate512.mm -o /tmp/gate512
// stdout: GPU trace in CSV, stderr: checks. Small integer inputs keep FP32 sums exact.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <set>
#include <utility>

static void check(bool ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", (message ?: @"Metal failure").UTF8String);
        exit(1);
    }
}

int main() { @autoreleasepool {
    constexpr unsigned K = 2048, N = 512;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    check(gpu != nil, @"Metal device unavailable");
    NSError *error = nil;
    auto source = [NSString stringWithContentsOfFile:@"scripts/gate512.metal"
                                    encoding:NSUTF8StringEncoding error:&error];
    check(source != nil, error.localizedDescription);
    auto lib = [gpu newLibraryWithSource:source options:nil error:&error];
    check(lib != nil, error.localizedDescription);
    auto fn = [lib newFunctionWithName:@"gate512"];
    check(fn != nil, @"gate512 missing");
    auto pipeline = [gpu newComputePipelineStateWithFunction:fn error:&error];
    check(pipeline != nil, error.localizedDescription);
    auto queue = [gpu newCommandQueue];
    const unsigned width = (unsigned)pipeline.threadExecutionWidth;
    fprintf(stderr, "%s, SIMD width %u, pipeline max threads per group %lu\n",
            gpu.name.UTF8String, width, (unsigned long)pipeline.maxTotalThreadsPerThreadgroup);
    auto X = [gpu newBufferWithLength:K*sizeof(float) options:MTLResourceStorageModeShared];
    auto W = [gpu newBufferWithLength:N*K*sizeof(float) options:MTLResourceStorageModeShared];
    auto Y = [gpu newBufferWithLength:N*sizeof(float) options:MTLResourceStorageModeShared];
    auto ids = [gpu newBufferWithLength:N*4*sizeof(uint32_t) options:MTLResourceStorageModeShared];
    check(queue && X && W && Y && ids, @"Allocation failed");
    float *x = (float*)X.contents, *w = (float*)W.contents;
    float reference[N] = {};
    uint32_t seed = 23;
    auto sample = [&]() {
        seed = 1664525u*seed+1013904223u;
        return float(int((seed>>24)%15)-7);
    };
    for (unsigned k=0; k<K; ++k) {
        x[k] = sample();
        for (unsigned c=0; c<N; ++c) {
            w[k*N+c] = sample();
            reference[c] += x[k]*w[k*N+c];
        }
    }
    puts("group_size,grid_id,group_id,local_id,simd_id,lane,gpu_y,cpu_y");
    for (unsigned size : {16u,32u,64u,128u,256u,512u}) {
        if (size > pipeline.maxTotalThreadsPerThreadgroup) continue;
        memset(Y.contents, 0xff, Y.length);
        memset(ids.contents, 0xff, ids.length);
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        check(encoder != nil, @"Encoder failed");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:X offset:0 atIndex:0];
        [encoder setBuffer:W offset:0 atIndex:1];
        [encoder setBuffer:Y offset:0 atIndex:2];
        [encoder setBuffer:ids offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(size,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        check(command.status == MTLCommandBufferStatusCompleted, command.error.localizedDescription);
        std::set<unsigned> groups;
        std::set<std::pair<unsigned,unsigned>> simds;
        for (unsigned c=0; c<N; ++c) {
            const uint32_t *p = (const uint32_t*)ids.contents+4*c;
            float y = ((const float*)Y.contents)[c];
            printf("%u,%u,%u,%u,%u,%u,%.0f,%.0f\n",size,c,p[0],p[1],p[2],p[3],y,reference[c]);
            check(y == reference[c], @"Output mismatch");
            check(p[0] == c/size && p[1] == c%size, @"Unexpected 1D threadgroup mapping");
            check(p[2] == p[1]/width && p[3] == p[1]%width, @"SIMD mapping differs from 1D example");
            groups.insert(p[0]);
            simds.emplace(p[0],p[2]);
        }
        fprintf(stderr,"size %u: %zu groups, %zu SIMD groups, %u outputs and IDs verified\n",
                size,groups.size(),simds.size(),N);
    }
}}
