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
    id<MTLCommandBuffer> command, draft;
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
    // Store K in strips of 32 for a complete 16-column SIMD matrix.
    void reorder(Expert &e, uint width, uint format) {
        for (auto b : buffers) {
            bool scale = b.gpuAddress == (uint64_t)e.scales;
            if (!scale && b.gpuAddress != (uint64_t)e.data) continue;
            uint size = format==MX ? (scale ? 1 : 32) : (scale ? 2 : 16);
            auto dst = (uchar *)b.contents;
            auto src = (uchar *)malloc(b.length);
            if (!src) throw std::bad_alloc();
            memcpy(src,dst,b.length);
            uint steps = width/32;
            // Put each SIMD lane's four groups of four codes together.
            dispatch_apply(128*D/16, DISPATCH_APPLY_AUTO, ^(size_t i) {
                for (uint k=0; k<steps; ++k) {
                    uchar *out = dst+(i*steps+k)*16*size;
                    for (uint j=0; j<16; ++j) {
                        const uchar *p = src+((i*16+j)*steps+k)*size;
                        if (scale) {
                            for (uint c=0; c<size; ++c)
                                out[(j%8)*2*size+2*c+j/8] = p[c];
                            continue;
                        }
                        for (uint a=0; a<8; ++a) {
                            uint lane = (j%4)*2+(j%8)/4*16+(a%2)+(a/2%2)*8;
                            uint index = 4*lane+j/8+(a/4)*2;
                            if (size==32) {
                                ((uint *)out)[index] = ((const uint *)p)[a];
                                continue;
                            }
                            // Transpose each lane's 4x4 FP4 codes. A shift
                            // then selects the same nibble in four halfwords.
                            uint codes = ((const uint16_t *)p)[a];
                            for (uint u=0; u<4; ++u) {
                                auto &word = ((uint16_t *)out)[4*lane+u];
                                if (index%4 == 0) word = 0;
                                word |= ((codes>>(4*u))&15) << (4*(index%4));
                            }
                        }
                    }
                }
            });
            free(src);
        }
    }
    void allocateIO(Step &s) {
        s.tokens = (Token *)allocate(sizeof(Token)*Batch, nullptr);
        input = buffers.back();
        s.result = (uint *)allocate(sizeof(uint)*2*Batch, nullptr);
        result = buffers.back();
    }
    void activate() {}
    // The cache buffers use shared storage. Resolve their GPU addresses
    // only between completed command buffers, never during a dispatch.
    void *host(const void *p, size_t n) {
        for (auto it=buffers.rbegin(); it!=buffers.rend(); ++it) {
            id<MTLBuffer> b = *it;
            auto off = uintptr_t(p)-b.gpuAddress;
            if (off<b.length && n<=b.length-off) return (char *)b.contents+off;
        }
        throw std::runtime_error("invalid cache buffer");
    }
    void put(void *dst, const void *src, size_t n) { memcpy(host(dst,n),src,n); }
    void get(void *dst, const void *src, size_t n) { memcpy(dst,host(src,n),n); }
    void copy(void *dst, const void *src, size_t n) { put(dst,host(src,n),n); }
    void begin(Step &s, const Token *in) {
        draft = nil;
        memcpy(input.contents, in, s.rowsN*sizeof(Token));
        open();
    }
    void open() {
        command = [queue commandBuffer];
        encoder = [command computeCommandEncoder];
        [encoder useResources:buffers.data() count:buffers.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    void flush() {
        [encoder endEncoding];
        [command commit];
        draft = command;
        open();
    }
    void launch(Kernel k, const Step &s, uint groups, uint threads, uint rows) {
        [encoder setComputePipelineState:k];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(groups, rows, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void finish(const Step &s, int32_t *out) {
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (draft.error) throw std::runtime_error(draft.error.localizedDescription.UTF8String);
        if (command.error) throw std::runtime_error(command.error.localizedDescription.UTF8String);
        memcpy(out, result.contents, (s.outputs+s.drafts)*sizeof(int32_t));
    }
};
#include "engine.h"
