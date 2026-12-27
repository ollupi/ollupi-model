// xcrun clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal scripts/m6_fma.mm -o /tmp/m6-fma
// FP32 arithmetic probe. Measures a shader, not the GPU's peak or a Q4_K projection.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

static const char *shader = R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void fma_probe(device float4 *out [[buffer(0)]],
                      constant uint &n [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    float4 a = float4(0.997f, 0.998f, 0.999f, 0.9995f);
    float4 b = float4(0.00032f, 0.00017f, 0.00021f, 0.00012f);
    float4 x = float4(0.1f,0.2f,0.3f,0.4f) + float(id & 1023u) / 1024.f;
    float4 y = x + 1.f, z = x + 2.f, w = x + 3.f;
    for (uint i=0; i<n; ++i) {
        x = fma(x, a, b);
        y = fma(y, a, b);
        z = fma(z, a, b);
        w = fma(w, a, b);
    }
    out[4*id] = x;
    out[4*id+1] = y;
    out[4*id+2] = z;
    out[4*id+3] = w;
}
)METAL";

static void require(bool ok, const char* msg) {
    if (!ok) { fprintf(stderr, "Failed: %s\n",msg); exit(1); }
}

int main() { @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    require(device != nil, "Metal device");
    NSError *error = nil;
    auto opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:shader] options:opts error:&error];
    require(lib != nil, error.localizedDescription.UTF8String);
    auto kernel = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fma_probe"] error:&error];
    require(kernel != nil, error.localizedDescription.UTF8String);
    auto queue = [device newCommandQueue];
    constexpr unsigned threads = 65536, width = 16;
    auto out = [device newBufferWithLength:threads*width*sizeof(float) options:MTLResourceStorageModeShared];
    require(out && queue && kernel.maxTotalThreadsPerThreadgroup >= 256, "probe buffers or pipeline");
    printf("device,threads,simd_width,round,iters,order,gpu_us,fp32_tflops,verified_values\n");
    for (int r=-4; r<15; ++r) for (int j=0; j<2; ++j) { @autoreleasepool {
        unsigned n = ((r+j)%2 == 0) ? 512 : 1024;
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:kernel];
        [encoder setBuffer:out offset:0 atIndex:0];
        [encoder setBytes:&n length:sizeof(n) atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusCompleted, command.error.localizedDescription.UTF8String);
        double t = command.GPUEndTime-command.GPUStartTime;
        require(std::isfinite(t) && t>0, "timing");
        const float a[]={0.997f,0.998f,0.999f,0.9995f}, b[]={0.00032f,0.00017f,0.00021f,0.00012f};
        const float x[]={0.1f,0.2f,0.3f,0.4f};
        const float *result = (const float*)out.contents;
        for (unsigned tid : {0u,891u,28721u,threads-1}) for(unsigned k=0;k<width;++k){
            float v = (x[k%4]+float(tid%1024)/1024.f) + float(k/4);
            for (unsigned i=0;i<n;++i) v = std::fma(v,a[k%4],b[k%4]);
            require(result[width*tid+k]==v, "CPU vs GPU FMA");
        }
        if (r>=0) printf("%s,%u,%lu,%d,%u,%d,%.6f,%.8f,64\n",device.name.UTF8String,
                         threads,(unsigned long)kernel.threadExecutionWidth,r,n,j,t*1e6,2.*threads*width*n/t/1e12);
    }}
}}
