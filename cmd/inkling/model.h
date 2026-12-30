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
enum { Tile = 4 };
#else
enum { Tile = 1 };
#endif

enum { D = 2304, Vocab = 200058, Batch = InkBatch, Tail = 3 + Batch + InkRewind,
       Window = 1024 + Batch + InkRewind, NV = 0, MX = 1, IQ = 2, Q8 = 3 };

struct Input {
    GPU const float *query, *message;
    GPU const bf *norm, *down, *gain, *forget;
};

struct Expert {
    GPU const uchar *data, *scales;
    GPU const float *amax, *denom;
};

struct Layer {
    Input input[4];
    GPU const bf *proj[8], *conv[4], *qScale, *rScale, *relative, *out, *router;
    GPU const float *bias;
    Expert up, down;
    uint format, globalAttn;
};

struct Row {
    float blocks[7][D], mix[3][D], message[3][D];
    bf pair[3][2*D], down[3][64], input[3][D];
    bf q[3072], rel[384], gate[3072], sink[24], dyn[2][32];
    bf attended[3072];
    float partial[24][16][130];
    float scores[128], routes[8];
    uint ids[8];
    float quant[8][D], outer[8];
    bf output[8][D], active[8][1152];
};

struct History {
    bf kv[2][1024], residual[2][D];
};

struct KV {
    bf k[1024], v[1024];
};

struct Step {
    GPU const bf *embed, *embedNorm, *head;
    GPU const Layer *layer;
    GPU Row *rows;
    GPU const Token *tokens;
    GPU History *history;
    GPU KV *cache;
    GPU float *logits;
    GPU uint *result;
    uint rowsN, outputs, stride, blocks, loop, mlp, boundary;
};
