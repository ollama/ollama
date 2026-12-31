// Shared between the C++ launcher, Metal and CUDA. Only the weights are
// shared across passes. KV and convolution history are indexed by visit.
#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define GPU device
typedef bfloat bf;
#elif defined(__CUDACC__)
#include <cuda_bf16.h>
#define GPU
typedef __nv_bfloat16 bf;
typedef unsigned int uint;
typedef unsigned char uchar;
#else
#define GPU
typedef unsigned short bf;
typedef unsigned int uint;
typedef unsigned char uchar;
#endif

#if defined(__METAL_VERSION__) || defined(__APPLE__)
enum { Tile = 16, QueryRows = 16, ExpertRows = 32, Gemm = 64 };
#else
enum { Tile = 8, QueryRows = 32, ExpertRows = 32, Gemm = 4 };
#endif

enum { Splits = 4, SplitAt = 512, D = 2304, Vocab = 200058, LogitStride = (Vocab+63)/64*64, Batch = InkBatch,
       NV = 0, MX = 1, IQ = 2, Q8, Q4, Q5, Q4K, Q5K, Q6K };

struct Input {
    GPU const float *query, *message;
    GPU const bf *norm, *down, *gain, *forget;
};

struct Expert {
    GPU const uchar *data, *scales;
    GPU const float *amax, *denom;
    uint format;
};

struct Layer {
    Input input[4];
    GPU const bf *proj[8], *conv[4], *qScale, *rScale, *relative, *out, *router;
    GPU const float *bias;
    Expert up, down;
    uint globalAttn;
};

enum { ContextFC = 1, ContextKV, Taps, QKV, GateUp, Selector };

struct DraftLayer {
    GPU const bf *ctxK, *ctxV, *ctxNorm;
    GPU const bf *norm[2], *taps[2], *base[2], *q, *k, *v, *qn, *kn, *o, *gate, *up, *down;
};

// 256 recurrent outputs and their bias rounded to a matrix tile.
enum { FoldWidth = 272 };

struct Draft {
    GPU const bf *fc, *hidden, *norm, *selector, *pred, *succ;
    GPU const bf *fuse, *mixNorm[4], *mask, *recurrent, *recurrentBias, *shift;
    uint count, heads, intermediate;
    DraftLayer layers[5];
};

struct DraftRow {
    bf ctx[5][2][1024];
    bf taps[4*D], h[D], normalized[D], dynamic[576], conv[D], out[D];
    bf q[4096], k[1024], v[1024], att[4096], gate[4*D], up[4*D], selector[256];
    float scores[16];
    uint choices[16];
};

struct alignas(128) Row {
    // Only the partial sum between attention and the MLP needs FP32.
    bf blocks[7][D];
    float current[D], mix[3][D], message[3][D];
    bf pair[3][2*D], down[3][64], input[3][D];
    bf q[3072], rel[384], gate[3072], sink[24];
#if !defined(__APPLE__) && !defined(__METAL_VERSION__)
    bf padding[104]; // Align the fused Q, relative, gate and sink product to 128 columns.
#endif
    bf dyn[2][32];
    alignas(128) bf attended[3072];
    // Attention, loop controllers and experts run in separate phases.
    union {
        float partial[32][Splits*130];
        float control[3][2*D];
        float quant[8][D];
        struct { uint packed[4096], staged[72*4*72]; } bank;
    };
    uint winners[4*((Vocab+1023)/1024)];
    float scores[128], routes[8];
    uint ids[8];
    float outer[8];
    alignas(128) bf output[8][D], active[8][1152];
};

struct History {
    bf kv[2][1024], residual[2][D];
};

struct KV {
    bf k[1024], v[1024];
};

struct Page { GPU KV *data; };

// The eight routes of a token are distinct, so each expert sees at
// most Batch rows. Both expert projections share the same gather list.
struct Routes {
    uint size, count[128], tile[128+Batch], pairs[128][Batch];
};

struct Step {
    GPU uchar *screen;
    GPU Routes *routes;
    GPU const bf *embed, *embedNorm, *head;
    GPU const Layer *layer;
    GPU Row *rows;
    GPU Token *tokens;
    GPU const Draft *draft;
    GPU const bf *from, *weights;
    GPU bf *dest;
    uint width, columns, pitch;
    GPU DraftRow *dr;
    uint draftOffset[5];
    GPU bf *feature, *fold;
    uint op, di, drafts, tail, promptStride;
    GPU History *history, *saved;
    uint offset;
    GPU float *logits;
    GPU uint *result;
    GPU Page *pages[2];
    uint pageCount;
    uint slices, grouped, rowsN, outputs, localKV, blocks, loop, mlp, boundary;
};
