#import <Metal/Metal.h>
#include "runner.h"
#include "model.h"
#include <stdexcept>
#include <vector>

struct Device {
    bool grouped = true;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    id<MTLLibrary> library;
    id<MTLBuffer> input, result;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    std::vector<id<MTLBuffer>> buffers;

    std::vector<id<MTLComputePipelineState>> pipelines;
    ~Device() {
        for (auto k : pipelines) [k release];
        for (auto b : buffers) [b release];
        [library release];
        [queue release];
        [gpu release];
    }
    void init(const char *src) {
        if (!queue) throw std::runtime_error("Metal unavailable");
        if (![gpu supportsFamily:MTLGPUFamilyApple10])
            throw std::runtime_error("Inkling matrix kernels require an Apple M5 or newer");
        NSError *err = nil;
        library = [gpu newLibraryWithSource:@(src) options:nil error:&err];
        if (!library) throw std::runtime_error(err.localizedDescription.UTF8String);
    }
    using Kernel = id<MTLComputePipelineState>;
    Kernel compile(const char *name) {
        NSError *err = nil;
        auto f = [library newFunctionWithName:@(name)];
        auto k = [gpu newComputePipelineStateWithFunction:f error:&err];
        [f release];
        if (!k) throw std::runtime_error(err.localizedDescription.UTF8String);
        pipelines.push_back(k);
        return k;
    }
    size_t remaining() {
        size_t limit = gpu.recommendedMaxWorkingSetSize;
        size_t used = gpu.currentAllocatedSize;
        return limit > used ? limit-used : 0;
    }
    void *allocate(size_t size, const void *data) {
        auto b = [gpu newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("Metal allocation failed");
        if (data) memcpy(b.contents, data, size);
        buffers.push_back(b);
        return (void *)b.gpuAddress;
    }
    void allocateIO(Step &s) {
        s.tokens = (Token *)allocate(sizeof(Token)*Batch, nullptr);
        input = buffers.back();
        s.result = (uint *)allocate(sizeof(uint)*2*Batch, nullptr);
        result = buffers.back();
    }
    void begin(Step &s, const Token *in) {
        memcpy(input.contents, in, s.rowsN*sizeof(Token));
        command = [queue commandBuffer];
        encoder = [command computeCommandEncoder];
        [encoder useResources:buffers.data() count:buffers.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    void launch(Kernel k, const Step &s, uint groups, uint threads, uint rows) {
        [encoder setComputePipelineState:k];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, groups, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void finish(const Step &s, int32_t *out) {
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.error) throw std::runtime_error(command.error.localizedDescription.UTF8String);
        memcpy(out, result.contents, (s.outputs+s.drafts)*sizeof(int32_t));
    }
};
#include "engine.h"
