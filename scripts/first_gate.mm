// 在 ollupi-model 根目录运行，命令见 notes/2026-12-23-metal-kernel.md。
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>

static void check(bool ok, NSString *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", (message ?: @"Metal error").UTF8String);
        exit(1);
    }
}

int main() { @autoreleasepool {
    // 1. CPU 准备数据和 GPU 程序。
    const float X[4] = {2, 3, 4, 5};
    const float W[16] = { 1,  2,  3,  4,
                          5,  6,  7,  8,
                          9, 10, 11, 12,
                         13, 14, 15, 16};
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    check(gpu != nil, @"No Metal device");
    NSError *error = nil;
    auto source = [NSString stringWithContentsOfFile:@"scripts/first_gate.metal"
                                           encoding:NSUTF8StringEncoding error:&error];
    check(source != nil, error.localizedDescription);
    auto lib = [gpu newLibraryWithSource:source options:nil error:&error];
    check(lib != nil, error.localizedDescription);
    auto fn = [lib newFunctionWithName:@"gate4"];
    check(fn != nil, @"Missing kernel gate4");
    auto pipeline = [gpu newComputePipelineStateWithFunction:fn error:&error];
    check(pipeline != nil, error.localizedDescription);

    // 2. 三块共享缓冲区，索引与 kernel 的 buffer(0/1/2) 一一对应。
    auto x = [gpu newBufferWithBytes:X length:sizeof(X) options:MTLResourceStorageModeShared];
    auto w = [gpu newBufferWithBytes:W length:sizeof(W) options:MTLResourceStorageModeShared];
    auto y = [gpu newBufferWithLength:4*sizeof(float) options:MTLResourceStorageModeShared];
    auto queue = [gpu newCommandQueue];
    auto command = [queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    check(x && w && y && encoder, @"Could not prepare buffers or encoder");
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:x offset:0 atIndex:0];
    [encoder setBuffer:w offset:0 atIndex:1];
    [encoder setBuffer:y offset:0 atIndex:2];

    // 3. 一次调度，一组四个线程。等待 GPU 写完，再从 CPU 读回 Y。
    [encoder dispatchThreads:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    check(command.status == MTLCommandBufferStatusCompleted, command.error.localizedDescription);
    const auto *Y = static_cast<const float *>(y.contents);
    printf("%s | SIMD width %lu | 1 threadgroup x 4 threads\n",
           gpu.name.UTF8String, (unsigned long)pipeline.threadExecutionWidth);

    // 4. 用 CPU 按行累加，逐列核对这个整数示例。
    float reference[4] = {};
    for (int k = 0; k < 4; ++k)
        for (int col = 0; col < 4; ++col)
            reference[col] += X[k] * W[4*k + col];
    const float expected[] = {118, 132, 146, 160};
    for (int col = 0; col < 4; ++col) {
        printf("Y[%d]  GPU=%g  CPU=%g\n", col, Y[col], reference[col]);
        check(Y[col] == reference[col] && Y[col] == expected[col], @"Mismatch");
    }
    puts("PASS");
}}
