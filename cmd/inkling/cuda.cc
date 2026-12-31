//go:build cuda && (linux || windows)

#include "runner.h"
#include "model.h"
#include <cuda.h>
#include <cublas_v2.h>
#include <nvrtc.h>
#include <stdexcept>
#include <string>
#include <cstdlib>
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
    CUstream stream = nullptr;
    cublasHandle_t blas = nullptr;
    void multiply(const bf *w, const bf *x, void *out, int width, int cols, int rows, bool fp32=false, int stride=sizeof(Row)/2, int pitch=0) {
        float alpha = 1, beta = 0;
        auto err = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, width,
            &alpha, w, CUDA_R_16BF, width, x, CUDA_R_16BF, stride, &beta,
            out, fp32 ? CUDA_R_32F : CUDA_R_16BF, pitch ? pitch : cols==LogitStride ? LogitStride : fp32 ? stride/2 : stride,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (err) throw std::runtime_error("CUDA matrix multiplication failed");
    }

    // One 1024 x 16 relative-position table shared by the 24 heads.
    void relative(const bf *w, Row *x, int n) {
        float alpha = 1, beta = 0;
        auto err = cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, 1024, n, 16,
            &alpha, w, CUDA_R_16BF, 1024, 0, x->rel, CUDA_R_16BF, sizeof(Row)/2, 16, &beta,
            x->quant, CUDA_R_16BF, sizeof(Row)/2, 1024, 24, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (err) throw std::runtime_error("CUDA relative projection failed");
    }

    // Projections on a common input can use a single cuBLAS call.
    void join(bf *dst, const bf *&src, size_t count) {
        check(cuMemcpyDtoD((CUdeviceptr)dst,(CUdeviceptr)src,count*2));
        check(cuMemFree((CUdeviceptr)src));
        src=dst;
    }
    void fuse(Layer &layer, const int *widths) {
        auto dst = (bf *)allocate(6656*D*2,nullptr);
        check(cuMemsetD8((CUdeviceptr)(dst+6552*D),0,104*D*2));
        for (int j=0; j<4; ++j) {
            join(dst,layer.proj[j],widths[j]*D);
            dst+=widths[j]*D;
        }
        for (auto &c : layer.input) if (c.gain) {
            auto dst = (bf *)allocate(2*D*64*2,nullptr);
            join(dst,c.gain,D*64);
            join(dst+D*64,c.forget,D*64);
        }
    }

    // Reorder once at load. A warp reads the 16 weight rows and their
    // block scales in the order expected by one Blackwell instruction.
    void reorder(Expert &e, uint width, uint format) {
        if (!grouped) return;
        uint bytes = width/(format == MX ? 1 : 2), size = 128*D*bytes;
        uint scales = size/(format == MX ? 32 : 8);
        CUdeviceptr tmp = (CUdeviceptr)allocate(size+scales,nullptr);
        CUdeviceptr dst = tmp+size;
        void *args[] = {&e.data, &e.scales, &tmp, &dst, &bytes, &format};
        check(cuLaunchKernel(compile("reorder"), size/4096, 1, 1, 256,1,1,0,nullptr,args,nullptr));
        check(cuMemcpyDtoD((CUdeviceptr)e.data,tmp,size));
        check(cuMemcpyDtoD((CUdeviceptr)e.scales,dst,scales));
        check(cuMemFree(tmp));
    }
    bool grouped = false;
    using Kernel = CUfunction;
    ~Device() {
        if (ctx) cuCtxSetCurrent(ctx);
        if (blas) cublasDestroy(blas);
        if (stream) cuStreamDestroy(stream);
        if (ctx) cuCtxDestroy(ctx);
    }
    void init(const char *src) {
        check(cuInit(0));
        CUdevice dev;
        check(cuDeviceGet(&dev, 0));
#if CUDA_VERSION >= 13000
        check(cuCtxCreate(&ctx, nullptr, 0, dev));
#else
        check(cuCtxCreate(&ctx, 0, dev));
#endif
        if (cublasCreate(&blas)) throw std::runtime_error("cannot initialize cuBLAS");
        check(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        if (cublasSetStream(blas,stream)) throw std::runtime_error("cannot set cuBLAS stream");
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
        if (major < 8) throw std::runtime_error("requires CUDA compute capability 8.0 or newer");
        std::string arch = "-arch=sm_" + std::to_string(10*major+minor);
        grouped = major == 12 && minor == 0;
        if (grouped) arch += "a";
        const char *path = std::getenv("CUDA_PATH");
        std::string include = std::string("-I") + (path ? path : "/usr/local/cuda") + "/include";
        const char *opts[] = {arch.c_str(), "--use_fast_math", include.c_str()};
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
        s.result = (uint *)allocate(sizeof(uint)*2*Batch, nullptr);
    }
    void *allocate(size_t bytes, const void *src) {
        CUdeviceptr p;
        check(cuMemAlloc(&p, bytes));
        if (src) check(cuMemcpyHtoD(p, src, bytes));
        return (void *)p;
    }
    void activate() { check(cuCtxSetCurrent(ctx)); }
    void put(void *dst, const void *src, size_t n) { check(cuMemcpyHtoD((CUdeviceptr)dst,src,n)); }
    void get(void *dst, const void *src, size_t n) { check(cuMemcpyDtoH(dst,(CUdeviceptr)src,n)); }
    void copy(void *dst, const void *src, size_t n) { check(cuMemcpyDtoD((CUdeviceptr)dst,(CUdeviceptr)src,n)); }
    void begin(Step &s, const Token *in) {
        put(s.tokens,in,s.rowsN*sizeof(Token));
    }
    void launch(Kernel k, const Step &s, uint groups, uint threads, uint rows) {
        void *params[] = {(void *)&s};
        check(cuLaunchKernel(k, groups, rows, 1, threads, 1, 1, 0, stream, params, nullptr));
    }
    void finish(const Step &s, int32_t *out) {
        check(cuMemcpyDtoH(out, (CUdeviceptr)s.result, (s.outputs+s.drafts)*sizeof(int32_t)));
    }
};
#include "engine.h"
