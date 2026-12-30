//go:build cuda

#include "runner.h"
#include "model.h"
#include <cuda.h>
#include <nvrtc.h>
#include <stdexcept>
#include <string>
#include <vector>

static void check(CUresult r) {
    if (r == CUDA_SUCCESS) return;
    const char *msg = nullptr;
    cuGetErrorString(r, &msg);
    throw std::runtime_error(msg ? msg : "CUDA error");
}

struct Device {
    CUcontext ctx = nullptr;
    CUmodule module;
    using Kernel = CUfunction;
    ~Device() { if (ctx) cuCtxDestroy(ctx); }
    void init(const char *src) {
        check(cuInit(0));
        CUdevice dev;
        check(cuDeviceGet(&dev, 0));
#if CUDA_VERSION >= 13000
        check(cuCtxCreate(&ctx, nullptr, 0, dev));
#else
        check(cuCtxCreate(&ctx, 0, dev));
#endif
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
        std::string arch = "-arch=sm_" + std::to_string(10*major+minor);
        const char *opts[] = {arch.c_str(), "--use_fast_math", "-I/usr/local/cuda/include"};
        nvrtcProgram p;
        if (nvrtcCreateProgram(&p, src, "inkling.cu", 0, nullptr, nullptr))
            throw std::runtime_error("nvrtcCreateProgram failed");
        if (nvrtcCompileProgram(p, 3, opts)) {
            size_t n;
            nvrtcGetProgramLogSize(p, &n);
            std::vector<char> log(n);
            nvrtcGetProgramLog(p, log.data());
            nvrtcDestroyProgram(&p);
            throw std::runtime_error(log.data());
        }
        size_t n;
        nvrtcGetCUBINSize(p, &n);
        std::vector<char> cubin(n);
        nvrtcGetCUBIN(p, cubin.data());
        nvrtcDestroyProgram(&p);
        check(cuModuleLoadData(&module, cubin.data()));
    }
    Kernel compile(const char *name) {
        CUfunction fn;
        check(cuModuleGetFunction(&fn, module, name));
        return fn;
    }
    size_t remaining() {
        size_t free, total;
        check(cuMemGetInfo(&free, &total));
        return free - free/20; // leave room for driver allocations
    }
    void allocateIO(Step &s) {
        s.tokens = (Token *)allocate(sizeof(Token)*Batch, nullptr);
        s.result = (uint *)allocate(sizeof(uint)*Batch, nullptr);
    }
    void *allocate(size_t bytes, const void *src) {
        CUdeviceptr p;
        check(cuMemAlloc(&p, bytes));
        if (src) check(cuMemcpyHtoD(p, src, bytes));
        return (void *)p;
    }
    void begin(Step &s, const Token *in) {
        check(cuCtxSetCurrent(ctx));
        check(cuMemcpyHtoD((CUdeviceptr)s.tokens, in, s.rowsN*sizeof(Token)));
    }
    void launch(Kernel k, const Step &s, uint groups, uint threads, uint rows) {
        void *params[] = {(void *)&s};
        check(cuLaunchKernel(k, rows, groups, 1, threads, 1, 1, 0, nullptr, params, nullptr));
    }
    void finish(const Step &s, int32_t *out) {
        check(cuMemcpyDtoH(out, (CUdeviceptr)s.result, s.outputs*sizeof(int32_t)));
    }
};
#include "engine.h"
