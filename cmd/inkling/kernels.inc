// Inkling 2 Mini, fixed shapes. One workgroup row per input token, one
// SIMD group per dot product. Both devices use 32 lanes.
#ifdef __METAL_VERSION__
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define PARAM constant Step &
#define INC(x) atomic_fetch_add_explicit((device atomic_uint *)&(x),1u,memory_order_relaxed)
#define FN inline
#define SHARED threadgroup
#define LOCAL threadgroup
#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define KERNEL(name) kernel void name(constant Step &s [[buffer(0)]], uint2 grid [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]])
#define groupX grid.y
#define rowID grid.x
#define groupCount groups.y
#define broadcast(x,i) simd_broadcast(x, ushort(i))
#define bits(x) as_type<uint>(x)
#define asfloat(x) as_type<float>(x)
#define ashalf(x) as_type<half>(x)
#else
#define PARAM const Step &
#define INC(x) atomicAdd(&(x),1u)
#define FN __device__ __forceinline__
#define SHARED __shared__
#define LOCAL
#define SYNC() __syncthreads()
#define KERNEL(name) extern "C" __global__ void name(Step s)
#define groupX blockIdx.y
#define rowID blockIdx.x
#define groupCount gridDim.y
#define t threadIdx.x
#define broadcast(x,i) __shfl_sync(0xffffffff,x,i)
#define bits(x) __float_as_uint(x)
#define asfloat(x) __uint_as_float(x)
#define ashalf(x) __ushort_as_half(x)
#define INFINITY __int_as_float(0x7f800000)
FN float simd_sum(float x) {
    for (int i=16; i; i/=2) x += __shfl_xor_sync(0xffffffff,x,i);
    return x;
}
FN float simd_max(float x) {
    for (int i=16; i; i/=2) x = fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
FN uint simd_min(uint x) { return __reduce_min_sync(0xffffffff,x); }
#endif

#define LANE (t%32)
#define COL (groupX*4+t/32)
#define X s.rows[rowID]
#define TOK s.tokens[rowID]
#define L (*s.layer)
#define HIST(posn) s.history[TOK.slot*s.tail+((posn)%s.tail)]
#define CACHE(posn) s.cache[TOK.slot*s.stride+((posn)%s.stride)]
#define PART(j) L.input[s.mlp ? 3 : (j)]

template<typename T>
FN float rms(GPU const T *x, uint lane) {
    float sq = 0;
    for (uint i=lane; i<D; i+=32) sq += float(x[i])*float(x[i]);
    return rsqrt(simd_sum(sq)/D + 1.e-6f);
}

template<int W>
FN float product(GPU const bf *x, GPU const bf *w, uint lane) {
    float v = 0;
#ifdef __METAL_VERSION__
    for (uint i=lane; i<W/4; i+=32)
        v += dot(float4(((GPU const bfloat4 *)x)[i]), float4(((GPU const bfloat4 *)w)[i]));
#else
    #pragma unroll
    for (uint i=lane; i<W/2; i+=32) {
        float2 a = __bfloat1622float2(((const __nv_bfloat162 *)x)[i]);
        float2 b = __bfloat1622float2(((const __nv_bfloat162 *)w)[i]);
        v += a.x*b.x+a.y*b.y;
    }
#endif
    return simd_sum(v);
}

// Place each E2M1 nibble directly into a half. The common exponent
// adjustment (2^14) can be applied once after the dot product.
#ifdef __METAL_VERSION__
FN float4 unpack4(uint packed) {
    uint v = packed | (packed<<12);
    uint2 pair(v,v>>8);
    return float4(as_type<half4>(((pair & 0x00070007u)<<9) | ((pair & 0x00080008u)<<12)));
}
#endif

FN float fp8(uchar x) {
    unsigned short h = ((x&127u)<<7) | ((x&128u)<<8);
    return float(ashalf(h))*256.f;
}

// A SIMD group computes 16 columns for a tile of input rows. Keep
// single-token decoding on the simpler vector path.
#ifdef __METAL_VERSION__
enum { Results = 8 };
#else
enum { Results = 4 };
#endif
struct Product {
    float v[16];
    FN uint row(uint i, uint lane) const {
#ifdef __METAL_VERSION__
        return lane/2%4+lane/16*4+i/4*8;
#else
        return lane%4*2+i%2;
#endif
    }
    FN uint col(uint i, uint lane) const {
#ifdef __METAL_VERSION__
        return (lane%2+lane/8%2*2)*4+i%4;
#else
        return lane/4+i/2*8;
#endif
    }
};

// GGUF stores the up and gate rows in separate halves. The activation
// kernel consumes pairs, just as it does for the publisher's banks.
template<int W>
FN uint ggRow(uint r) {
    return W == D ? r/D*D + (r%2)*(D/2) + (r%D)/2 : r;
}

template<int W>
FN GPU const bf *ggInput(GPU const Row *rows, uint pair) {
    return W == D ? rows[pair/8].input[0] : rows[pair/8].active[pair%8];
}

template<int W, bool Bank = false, bool Mx = false, uint Tiles = 1, bool GG = false>
FN Product dense(GPU const bf *x, uint stride, GPU const bf *w, uint n, uint cols, uint lane,
                 GPU const Row *rows = nullptr, GPU const uint *pairs = nullptr,
                 GPU const Expert *bank = nullptr, uint base = 0) {
    Product p = {};
#ifdef __METAL_VERSION__
    constexpr auto spec = mpp::tensor_ops::matmul2d_descriptor(
        16*Tiles,16,32,false,true,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<spec,execution_simdgroup> mul;
    auto a = mul.template get_left_input_cooperative_tensor<bf,bf,float>();
    auto b = mul.template get_right_input_cooperative_tensor<bf,bf,float>();
    auto d = mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>,remove_addrspace_t<decltype(b)>,float>();
    for (uint i=0; i<8*Tiles; i++) d[i] = 0;
    uint r = p.row(0,lane), c = p.col(0,lane);
    #pragma unroll 4
    for (uint k=0; k<W; k+=32) {
        #pragma unroll
        for (uint h=0; h<4; h++) {
            uint i = r+(h%2)*8, j = k+(h/2)*16+c;
            bfloat4 xv, wv;
            if constexpr (GG) {
                uint off = ggRow<W>(base+i)*W+j;
                xv = *(device const bfloat4 *)(ggInput<W>(rows,pairs[min(n-1,i)])+j);
                for (uint u=0; u<4; ++u) wv[u] = bf(ggValue(bank->data,bank->format,off+u));
                if constexpr (Tiles == 2) {
                    uint next = pairs[min(n-1,i+16)];
                    bfloat4 v = *(device const bfloat4 *)(ggInput<W>(rows,next)+j);
                    for (uint u=0; u<4; ++u) a[16+4*h+u] = v[u];
                }
            } else if constexpr (Bank) {
                uint pair = pairs[min(n-1,i)], off = (base+i)*W+j;
                device const float *src = rows[pair/8].quant[W == D ? 0 : pair%8];
                xv = bfloat4(*(device const float4 *)(src+j));
                if constexpr (Tiles == 2) {
                    uint next = pairs[min(n-1,i+16)];
                    device const float *more = rows[next/8].quant[W == D ? 0 : next%8];
                    bfloat4 v = bfloat4(*(device const float4 *)(more+j));
                    for (uint u=0; u<4; ++u) a[16+4*h+u] = v[u];
                }
                if constexpr (Mx) {
                    uchar4 q = *(device const uchar4 *)(bank->data+off);
                    float scale = asfloat(uint(bank->scales[off/32])<<23);
                    for (uint z=0; z<4; z++) wv[z] = bf(fp8(q[z])*scale);
                } else {
                    uint q = *(device const ushort *)(bank->data+off/2);
                    wv = bfloat4(unpack4(q)*(16384.f*fp8(bank->scales[off/16])));
                }
            } else {
                xv = *(device const bfloat4 *)(x+min(n-1,i)*stride+j);
                wv = *(device const bfloat4 *)(w+min(cols-1,i)*W+j);
            }
            for (uint u=0; u<4; u++) { a[4*h+u] = xv[u]; b[4*h+u] = wv[u]; }
        }
        mul.run(a,b,d);
    }
    for (uint i=0; i<8*Tiles; i++) p.v[i] = d[i];
#else
#if __CUDA_ARCH__ == 1200
    if constexpr (Bank) {
        // Both block-scaled instructions consume 32 bytes per row.
        constexpr int bytes = Mx ? W : W/2, steps = bytes/32;
        uint g = lane/4, j = lane%4;
        const float *src[Tiles];
        #pragma unroll
        for (uint z=0; z<Tiles; ++z) {
            uint pair = pairs[min(n-1,g+z*8)];
            src[z] = rows[pair/8].quant[W == D ? 0 : pair%8];
        }
        const uint4 *codes = (const uint4 *)(bank->data+base*bytes)+lane;
        const uchar *sw = bank->scales+(base*steps+g*2+j%2)*(Mx ? 1 : 4);
        #pragma unroll 6
        for (uint i=0; i<steps; i++) {
            uint k = i*8;
            uint4 chunk = codes[i*32];
            uint ws = Mx ? sw[i*16] : ((const uint *)sw)[i*16];
            #pragma unroll
            for (uint z=0; z<Tiles; ++z) {
            const uint *input = (const uint *)src[z]+j;
            const uchar *sx = (const uchar *)src[z]+W;
            uint xs = Mx ? sx[i] : ((const uint *)sx)[i];
            float *acc = p.v+4*z;
#define BLOCK_MMA(instruction) asm(instruction \
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};" \
    : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]) \
    : "r"(chunk.x),"r"(chunk.y),"r"(chunk.z),"r"(chunk.w),"r"(input[k]),"r"(input[k+4]),"r"(ws),"r"(xs))
            if constexpr (Mx) {
                BLOCK_MMA("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 ");
            } else {
                BLOCK_MMA("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 ");
            }
#undef BLOCK_MMA
            }
        }
        return p;
    }
#endif
    // Share the BF16 MMA with dense projections. For GGUF, unpack a
    // fragment of the selected expert once for all rows in this tile.
    const uint *input[Tiles];
    for (uint z=0; z<Tiles; ++z) {
        uint row = min(n-1,lane/4+8*z);
        const bf *src = GG ? ggInput<W>(rows,pairs[row]) : x+row*stride;
        input[z] = (const uint *)src+lane%4;
    }
    #pragma unroll 2
    for (uint k=0; k<W/2; k+=8) {
        uint words[4];
        #pragma unroll
        for (uint i=0; i<4; ++i) {
            uint row = lane/4+(i%2 && cols>=16 ? 8 : 0);
            uint col = k+lane%4+i/2*4;
            if constexpr (GG) {
                uint offset = ggRow<W>(base+row)*W+col*2;
                bf lo = bf(ggValue(bank->data,bank->format,offset));
                bf hi = bf(ggValue(bank->data,bank->format,offset+1));
                words[i] = __bfloat16_as_ushort(lo) | (uint(__bfloat16_as_ushort(hi))<<16);
            } else words[i] = ((const uint *)w)[row*(W/2)+col];
        }
        #pragma unroll
        for (uint z=0; z<Tiles; ++z) {
            float *acc = p.v+4*z;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                : "r"(words[0]),"r"(words[1]),"r"(words[2]),"r"(words[3]),"r"(input[z][k]),"r"(input[z][k+4]));
        }
    }
#endif
    return p;
}

KERNEL(start) {
    if (rowID == 0) {
        if (!t) s.routes->size = 0;
        for (uint i=t; i<128; i+=32) s.routes->count[i] = 0;
    }
    GPU const bf *x = s.embed + TOK.id*D;
    float scale = rms(x,t);
    for (uint i=t; i<D; i+=32)
        X.blocks[0][i] = float(bf(float(x[i])*scale*float(s.embedNorm[i])));
}

KERNEL(carry) {
    uint i = groupX*128+t;
    X.blocks[5][i] = X.blocks[2][i];
    X.blocks[6][i] = X.blocks[3][i];
}

// One warp per source block, one workgroup per output. On repeated
// passes, run both the current mix and the previous pass's mix at once.
KERNEL(prepare) {
    uint j = s.loop ? groupX/2 : groupX;
    bool cross = s.loop && groupX%2;
    uint base = cross ? 5 : 0, n = cross ? 2 : s.blocks;
    GPU const Input &p = PART(j);
    GPU const float *q = cross ? p.message : p.query;
    SHARED float scale[5], score[5], reduce[8];
    uint warp = t/32;
    if (warp < n) {
        GPU const float *v = X.blocks[base+warp];
        float sq = 0, a = 0;
        #pragma unroll 12
        for (uint i=LANE; i<D; i+=32) {
            sq += v[i]*v[i];
            a += v[i]*q[i];
        }
        float r = n == 1 ? 1.f : rsqrt(simd_sum(sq)/D+1.e-6f);
        float z = simd_sum(a)*r/48.f;
        if (!LANE) { scale[warp] = r; score[warp] = z; }
    }
    SYNC();
    float peak = -INFINITY, sum = 0;
    for (uint b=0; b<n; b++) peak = max(peak,score[b]);
    float data[9] = {};
    for (uint b=0; b<n; b++) {
        float prob = exp(score[b]-peak);
        sum += prob;
        #pragma unroll
        for (uint k=0; k<9; k++) data[k] += X.blocks[base+b][t+256*k]*(scale[b]*prob);
    }
    float sq = 0;
    for (uint k=0; k<9; k++) { data[k] /= sum; sq += data[k]*data[k]; }
    sq = simd_sum(sq);
    if (!LANE) reduce[warp] = sq;
    SYNC();
    float r = rsqrt(simd_sum(LANE<8 ? reduce[LANE] : 0.f)/D + 1.e-6f);
    for (uint k=0; k<9; k++) {
        uint i = t+256*k;
        if (s.loop) {
            (cross ? X.message[j] : X.mix[j])[i] = data[k];
            X.pair[j][i+(cross ? D : 0)] = bf(data[k]*r);
        } else X.input[j][i] = bf(data[k]*r*float(p.norm[i]));
    }
}

KERNEL(compress) {
    if (s.rowsN>=16) {
        uint first = rowID*Tile, n = min(uint(Tile),s.rowsN-first), index = COL/4, col = COL%4*16;
        Product p = dense<2*D>(s.rows[first].pair[index],sizeof(Row)/2,PART(index).down+col*2*D,n,16,LANE);
        for (uint i=0; i<Results; ++i) {
            uint row = p.row(i,LANE);
            if (row<n) s.rows[first+row].down[index][col+p.col(i,LANE)] = bf(p.v[i]);
        }
        return;
    }
    uint j = COL/64, i = COL%64;
    float v = product<2*D>(X.pair[j],PART(j).down+i*2*D,LANE);
    if (!LANE) X.down[j][i] = bf(v);
}

KERNEL(control) {
    if (s.rowsN>=16) {
        uint first = rowID*Tile, n = min(uint(Tile),s.rowsN-first), index = COL*16/D, col = COL*16%D;
        GPU const bf *x = s.rows[first].down[index];
        Product a = dense<64>(x,sizeof(Row)/2,PART(index).gain+col*64,n,16,LANE);
        Product b = dense<64>(x,sizeof(Row)/2,PART(index).forget+col*64,n,16,LANE);
        for (uint i=0; i<Results; ++i) {
            uint row = a.row(i,LANE), c = col+a.col(i,LANE);
            if (row>=n) continue;
            GPU Row &z = s.rows[first+row];
            z.mix[index][c] = z.mix[index][c]*(1.f-tanh(b.v[i]))+z.message[index][c]*tanh(a.v[i]);
        }
        return;
    }
    uint j = COL/D, i = COL%D;
    float a = product<64>(X.down[j],PART(j).gain+i*64,LANE);
    float b = product<64>(X.down[j],PART(j).forget+i*64,LANE);
    if (!LANE) X.mix[j][i] = X.mix[j][i]*(1.f-tanh(b)) + X.message[j][i]*tanh(a);
}

KERNEL(normalize_input) {
    SHARED float partial[8];
    uint j = groupX;
    float sq = 0;
    for (uint i=t; i<D; i+=256) sq += X.mix[j][i]*X.mix[j][i];
    sq = simd_sum(sq);
    if (!LANE) partial[t/32] = sq;
    SYNC();
    float r = rsqrt(simd_sum(LANE<8 ? partial[LANE] : 0.f)/D + 1.e-6f);
    for (uint i=t; i<D; i+=256) X.input[j][i] = bf(X.mix[j][i]*r*float(PART(j).norm[i]));
}

// All query products, K, V and (on global layers) dynamic convolution taps.
// Input and output projections write directly into the appropriate
// history ring. Pad the 24 sinks to two tiles only in the grid.
template<bool Output>
FN void projection(PARAM s, uint first, uint col, uint lane) {
    bool tile = s.rowsN > 1;
    uint i = tile ? col*16 : col;
    if (i >= (Output ? uint(D) : 8608+64*L.globalAttn)) return;
    uint j = Output ? 8 : i<3072 ? 0 : i<3456 ? 1 : i<6528 ? 2 : i<6560 ? 3 :
                          i<8608 ? 4+(i-6560)/1024 : 6+(i-8608)/32;
    const uint base[] = {0,3072,3456,6528,6560,7584,8608,8640,0};
    i -= base[j];
    if (j == 3 && i>=24) return;
    uint cols = j == 3 ? 24-i : 16;
    uint part = (j<4 || !(s.loop || L.globalAttn)) ? 0 : 1+j%2;
    constexpr int width = Output ? 3072 : D;
    GPU const bf *w = (Output ? L.out : L.proj[j])+i*width;
    GPU const bf *x = Output ? s.rows[first].attended : s.rows[first].input[part];
    uint n = min(s.rowsN-first,uint(Tile));
    Product p = {};
    if (tile) p = dense<width>(x,sizeof(Row)/2,w,n,cols,lane);
    else p.v[0] = product<width>(x,w,lane);
    #pragma unroll
    for (uint u=0; u<Results; ++u) {
        if (!tile && (lane || u)) continue;
        uint k = tile ? p.row(u,lane) : 0, c = tile ? p.col(u,lane) : 0;
        if (k >= n || c >= cols) continue;
        GPU Row &row = s.rows[first+k];
        GPU const Token &token = s.tokens[first+k];
        GPU History &hist = s.history[token.slot*s.tail+token.pos%s.tail];
        GPU bf *dst = Output ? hist.residual[0] : j==0 ? row.q : j==1 ? row.rel :
                      j==2 ? row.gate : j==3 ? row.sink : j<6 ? hist.kv[j-4] : row.dyn[j-6];
        dst[i+c] = bf(p.v[u]);
    }
}

KERNEL(project) {
#ifndef __METAL_VERSION__
    if (s.rowsN >= 4) {
        uint i = groupX*128+t;
        HIST(TOK.pos).kv[i/1024][i%1024] = X.output[i/1024][i%1024];
        return;
    }
#endif
    projection<false>(s,Tile*rowID,COL,LANE);
}
KERNEL(output_proj) {
#ifndef __METAL_VERSION__
    if (s.rowsN >= 4) {
        uint i = groupX*128+t;
        HIST(TOK.pos).residual[0][i] = X.output[0][i];
        return;
    }
#endif
    projection<true>(s,Tile*rowID,COL,LANE);
}

KERNEL(prologue) {
    uint h = groupX;
    float temp = L.globalAttn ? 1.f + .1f*log(max(1.f,float(TOK.pos+1)/8192.f)) : 1.f;
    float q = 0;
    for (uint i=t; i<128; i+=32) {
        float v = float(X.q[h*128+i]);
        q += v*v;
    }
    float qs = min(1.f,sqrt(512.f)/(sqrt(simd_sum(q))+1.e-6f));
    for (uint i=t; i<128; i+=32) {
        uint k = h*128+i;
        X.q[k] = bf(float(X.q[k])*float(L.qScale[k])*qs*temp);
    }
    uint r = h*16+t;
    float rel = t<16 ? float(X.rel[r]) : 0;
    float rs = min(1.f,8.f/(sqrt(simd_sum(rel*rel))+1.e-6f));
    if (t<16) X.rel[r] = bf(rel*float(L.rScale[r])*rs*temp);
    if (h >= 8) return;
    for (uint j=0; j<2; j++) {
        float v[4], sq = 0;
        for (uint c=0; c<4; c++) {
            uint i = h*128+c*32+t;
            float sum = 0;
            for (uint k=0; k<4; k++) {
                uint lag = L.globalAttn ? k : 3-k;
                float w = L.globalAttn ? float(L.conv[j][k*1024+i])+float(X.dyn[j][h*4+k]) : float(L.conv[j][4*i+k]);
                if (TOK.pos >= lag) sum += w*float(HIST(TOK.pos-lag).kv[j][i]);
            }
            v[c] = float(bf((sum + float(HIST(TOK.pos).kv[j][i]))*(L.globalAttn ? 1.f/3.f : rsqrt(5.f))));
            sq += v[c]*v[c];
        }
        sq = simd_sum(sq);
        float scale = j ? rsqrt(sq/128+1.e-6f) : min(1.f,sqrt(512.f)/(sqrt(sq)+1.e-6f));
        GPU bf *dst = j ? CACHE(TOK.pos).v : CACHE(TOK.pos).k;
        for (uint c=0; c<4; c++) dst[h*128+c*32+t] = bf(v[c]*scale);
    }
}

// Eight independent online softmax reductions per head. Only the first
// partition includes the learned sink in its denominator.
KERNEL(attend) {
    bool draft = s.op == QKV;
    uint h = draft ? groupX : groupX%24, chunk = draft ? 0 : groupX/24;
    uint part = t/32, d = LANE*4, offset = (draft ? h/4 : h/3)*128+d;
    uint splits = draft || groupCount == 24 || TOK.pos < 256 ? 1 : 16;
    if (chunk >= splits) return;
    uint anchor = TOK.pos-rowID%8;
    uint n = draft ? 8+min(anchor,2048u) : L.globalAttn ? TOK.pos+1 : min(TOK.pos+1,1024u);
    float peak = draft ? -INFINITY : float(X.sink[h]), sum = (draft || part || chunk) ? 0.f : 1.f;
    float values[4] = {0}, q[4];
    GPU const bf *query = draft ? s.dr[rowID].q : X.q;
    for (uint c=0; c<4; c++) q[c] = float(query[h*128+d+c]);
    for (uint lag=chunk*8+part; lag<n; lag+=8*splits) {
        // The draft block is bidirectional. Only look behind its anchor
        // when reading the cache, so rejected proposals are invisible.
        GPU const bf *key, *value;
        if (draft && lag<8) {
            GPU const DraftRow &z = s.dr[rowID/8*8+lag];
            key = z.k; value = z.v;
        } else {
            GPU const KV &kv = draft ? s.draftCache[(TOK.slot*5+s.di)*s.draftStride+(anchor+7-lag)%s.draftStride]
                                     : CACHE(TOK.pos-lag);
            key = kv.k; value = kv.v;
        }
        float dot = 0;
        for (uint c=0; c<4; c++) dot += q[c]*float(key[offset+c]);
        float score = simd_sum(dot)*rsqrt(128.f);
        if (!draft && lag < 1024) {
            float a = LANE < 16 ? float(X.rel[h*16+LANE])*float(L.relative[LANE*1024+lag]) : 0.f;
            score += float(bf(simd_sum(a)));
        }
        float next = max(peak,score), keep = exp(peak-next), weight = exp(score-next);
        for (uint c=0; c<4; c++) values[c] = values[c]*keep + weight*float(value[offset+c]);
        sum = sum*keep + weight;
        peak = next;
    }
    SHARED float acc[4][256], peaks[8], sums[8];
    for (uint c=0; c<4; c++) acc[c][t] = values[c];
    if (!LANE) { peaks[part] = peak; sums[part] = sum; }
    SYNC();
    if (part) return;
    for (uint j=1; j<8; j++) peak = max(peak,peaks[j]);
    sum = 0;
    for (uint c=0; c<4; c++) values[c] = 0;
    for (uint j=0; j<8; j++) {
        float f = exp(peaks[j]-peak);
        for (uint c=0; c<4; c++) values[c] += acc[c][t+32*j]*f;
        sum += sums[j]*f;
    }
    if (splits > 1) {
        GPU float *dst = X.partial[h][chunk];
        for (uint c=0; c<4; c++) dst[d+c] = values[c];
        if (!t) { dst[128] = peak; dst[129] = sum; }
        return;
    }
    for (uint c=0; c<4; c++) {
        uint i = h*128+d+c;
        if (draft) s.dr[rowID].att[i] = bf(values[c]/sum);
        else X.attended[i] = bf(float(bf(values[c]/sum))/(1.f+exp(-float(X.gate[i]))));
    }
}

KERNEL(merge_attention) {
    if (TOK.pos < 256) return;
    uint i = groupX*128+t;
    float peak = -INFINITY, sum = 0, v = 0;
    for (uint j=0; j<16; j++) peak = max(peak,X.partial[groupX][j][128]);
    for (uint j=0; j<16; j++) {
        GPU const float *p = X.partial[groupX][j];
        float w = exp(p[128]-peak);
        v += p[t]*w;
        sum += p[129]*w;
    }
    X.attended[i] = bf(float(bf(v/sum))/(1.f+exp(-float(X.gate[i]))));
}

KERNEL(residual) {
    uint i = groupX*128+t;
    float sum = 0;
    for (uint k=0; k<4; k++)
        if (TOK.pos >= 3-k) sum += float(L.conv[2+s.mlp][4*i+k])*float(HIST(TOK.pos+k-3).residual[s.mlp][i]);
    float add = float(bf((sum+float(HIST(TOK.pos).residual[s.mlp][i]))*rsqrt(5.f)));
    GPU float &x = X.blocks[s.blocks-1][i];
    if (!s.mlp && s.boundary) x = add;
    else x = s.mlp ? float(bf(x+add)) : x+add;
}

KERNEL(router) {
    float v = product<D>(X.input[0],L.router+COL*D,LANE);
    if (!LANE) X.scores[COL] = v;
}

KERNEL(route) {
    float rank[4], value[4], selected[8], sum = 0;
    for (uint j=0; j<4; j++) {
        value[j] = 1.f/(1.f+exp(-X.scores[t+32*j]));
        rank[j] = value[j]+L.bias[t+32*j];
    }
    for (uint k=0; k<8; k++) {
        uint pick = 0;
        for (uint j=1; j<4; j++) if (rank[j]>rank[pick]) pick = j;
        float best = simd_max(rank[pick]);
        uint e = simd_min(rank[pick]==best ? t+32*pick : 128u);
        selected[k] = broadcast(value[pick],e%32);
        sum += selected[k];
        if (t == e%32) rank[pick] = -INFINITY;
        if (t == k) {
            e = min(e,127u);
            X.ids[k] = e;
            if (s.grouped) {
                uint offset = INC(s.routes->count[e]);
                if (offset < Batch) {
                    s.routes->pairs[e][offset] = 8*rowID+k;
                    if (offset%(Tile*s.grouped) == 0)
                        s.routes->tile[INC(s.routes->size)] = offset*128+e;
                }
            }
        }
    }
    if (!t) for (uint k=0; k<8; k++) X.routes[k] = sum ? 8.f*selected[k]/sum : 1.f;
}

FN float round8(float x) {
    float a = min(abs(x),448.f);
    float step = asfloat((max(121u,bits(a)>>23)-3u) << 23);
    return copysign(rint(a/step)*step,x);
}
FN float round4(float x) {
    float a = abs(x);
    return copysign(a>5 ? 6.f : a>=3.5f ? 4.f : a>2.5f ? 3.f : min(2.f,rint(2.f*a)*.5f),x);
}

// MX uses power-of-two scales. NVFP4 selects the smaller L1 error of
// two possible scales for each group of 16, with one shared outer scale.
#if __CUDA_ARCH__ == 1200
extern "C" __global__ void reorder(const uint *src, const uchar *scales, uint4 *dst, uchar *sw,
                                   uint bytes, uint format) {
    uint i = blockIdx.x*256+t, lane = LANE, steps = bytes/32;
    uint first = i/32/steps*16, k = i/32%steps;
    uint j = (first+lane/4)*bytes/4+k*8+lane%4;
    dst[i] = make_uint4(src[j],src[j+2*bytes],src[j+4],src[j+2*bytes+4]);
    if (lane<16) {
        uint r = (first+lane/2+(lane%2)*8)*steps+k;
        uint a = i/32*16+lane;
        if (format == MX) sw[a] = scales[r];
        else ((uint *)sw)[a] = ((const uint *)scales)[r];
    }
}

FN unsigned short e4(float a, float b) {
    unsigned short v;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(v) : "f"(a),"f"(b));
    return v;
}

FN uint e2(GPU const bf *x, float inv) {
    uint v;
    asm("{ .reg .b8 a,b,c,d; "
        "cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; cvt.rn.satfinite.e2m1x2.f32 b,%4,%3; "
        "cvt.rn.satfinite.e2m1x2.f32 c,%6,%5; cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; "
        "mov.b32 %0,{a,b,c,d}; }" : "=r"(v)
        : "f"(float(x[0])*inv),"f"(float(x[1])*inv),"f"(float(x[2])*inv),"f"(float(x[3])*inv),
          "f"(float(x[4])*inv),"f"(float(x[5])*inv),"f"(float(x[6])*inv),"f"(float(x[7])*inv));
    return v;
}
#endif

KERNEL(pack_input) {
    bool down = groupCount > 1;
    uint width = down ? 1152 : D;
    GPU bf *src = down ? X.active[groupX] : X.input[0];
    GPU float *dst = X.quant[groupX];
    if (L.up.format == MX) {
        for (uint i=t; i<width; i+=256) {
            float v = float(src[i]);
            float m = simd_max(abs(v));
            float scale = m ? exp2(ceil(log2(m/448.f))) : 1.f;
#if __CUDA_ARCH__ == 1200
            if (s.grouped) {
                if (!LANE) ((uchar *)dst)[width+i/32] = bits(scale)>>23;
                if (!(i%2)) ((unsigned short *)dst)[i/2] = e4(v/scale,float(src[i+1])/scale);
                continue;
            }
#endif
            dst[i] = round8(v/scale)*scale;
        }
        return;
    }
    float peak = 0;
    for (uint i=t; i<width; i+=256) peak = max(peak,abs(float(src[i])));
    peak = simd_max(peak);
    SHARED float partial[8];
    if (!LANE) partial[t/32] = peak;
    SYNC();
    peak = simd_max(LANE < 8 ? partial[LANE] : 0.f);
    if (!t) X.outer[groupX] = peak;
    uint i = t*16;
    if (i >= width) return;
    float normalizer = peak ? 1536.f/peak : 1.f;
    float m = 0;
    for (uint j=0; j<16; j++) m = max(m,abs(float(src[i+j])));
    float best = INFINITY;
    for (uint c=0; c<2; c++) {
        float scale = round8(m*(normalizer/(c ? 4.f : 6.f)));
        float inv = scale ? normalizer/scale : 0.f;
        float err = 0, v[16];
        for (uint j=0; j<16; j++) {
            float a = float(src[i+j]);
            v[j] = round4(a*inv)*scale;
            err += abs(a-v[j]*(peak/1536.f));
        }
        if (err < best) {
#if __CUDA_ARCH__ == 1200
            if (s.grouped) {
                ((uint2 *)dst)[t] = make_uint2(e2(src+i,inv),e2(src+i+8,inv));
                ((uchar *)dst)[width+t] = e4(scale,scale);
            } else
#endif
            for (uint j=0; j<16; j++) dst[i+j] = v[j];
            best = err;
        }
    }
}

template<bool Down>
FN float expert(GPU Row &x, GPU const Expert &w, uint format, uint col, uint lane) {
    const uint width = Down ? 1152 : D;
    uint route = col/D, e = x.ids[route], row = e*D+col%D;
    uint a = Down ? route : 0;
    float sum = 0;
    if (format >= IQ) {
        GPU const bf *input = Down ? x.active[route] : x.input[0];
        row = ggRow<width>(row);
        for (uint j=lane; j<width; j+=32)
            sum += float(input[j])*ggValue(w.data,format,row*width+j);
    } else if (format == MX) {
        for (uint j=lane; j<width; j+=32) {
            uint k = row*width+j;
            sum += x.quant[a][j]*fp8(w.data[k])*asfloat(uint(w.scales[k/32])<<23);
        }
    } else {
#ifdef __METAL_VERSION__
        GPU const float4 *input = (GPU const float4 *)x.quant[a];
        for (uint j=lane; j<width/8; j+=32) {
            uint k = row*(width/8)+j;
            uint v = ((GPU const uint *)w.data)[k];
            float dot8 = dot(input[2*j],unpack4(v & 65535u)) + dot(input[2*j+1],unpack4(v>>16));
            sum += dot8*fp8(w.scales[k/2]);
        }
#else
        #pragma unroll 6
        for (uint j=lane; j<width/2; j+=32) {
            uint k = row*(width/2)+j;
            uint pair = uint(w.data[k])*0x01001000u;
            uint h = (pair & 0x80008000u) | ((pair>>3)&0x0e000e00u);
            float2 b = __half22float2(*reinterpret_cast<__half2 *>(&h));
            float2 v = ((const float2 *)x.quant[a])[j];
            sum += (v.x*b.x+v.y*b.y)*fp8(w.scales[k/8]);
        }
#endif
        sum *= 16384.f;
    }
    sum = simd_sum(sum);
    if (format == NV) sum *= (x.outer[a]*w.amax[e])/(w.denom[0]*1536.f);
    return sum;
}

// A tile contains routes with a common expert. One read of the weight
// matrix serves every live row, with direct scatter back to (token, route).
template<bool Down, uint Tiles>
FN void grouped(PARAM s, uint tile, uint col, uint lane) {
    if (tile >= s.routes->size) return;
    uint info = s.routes->tile[tile], e = info%128, offset = info/128;
    uint n = min(min(s.routes->count[e],uint(Batch))-offset,uint(Tile*Tiles));
    GPU const uint *pairs = s.routes->pairs[e]+offset;
    GPU const Expert *w = Down ? &L.down : &L.up;
    constexpr int width = Down ? 1152 : D;
    uint base = e*D+col;
    Product p = w->format >= IQ ?
        dense<width,false,false,Tiles,true>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base) :
        w->format == MX ?
        dense<width,true,true,Tiles>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base) :
        dense<width,true,false,Tiles>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base);
    #pragma unroll
    for (uint i=0; i<Results*Tiles; ++i) {
        uint r = p.row(i%Results,lane)+i/Results*Tile;
        if (r >= n) continue;
        uint pair = pairs[r];
        GPU Row &x = s.rows[pair/8];
        float v = p.v[i];
        if (L.up.format == NV) v *= x.outer[Down ? pair%8 : 0]*w->amax[e]/(w->denom[0]*1536.f);
        x.output[pair%8][col+p.col(i%Results,lane)] = bf(v);
    }
}

KERNEL(expert_up) {
    if (s.grouped>1) return grouped<false,32/Tile>(s,groupX,rowID*64+t/32*16,LANE);
    if (s.grouped) return grouped<false,1>(s,groupX,rowID*64+t/32*16,LANE);
    float v = expert<false>(X,L.up,L.up.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(activate) {
    uint i = groupX*128+t, r = i/1152, j = (i%1152)*2;
    float g = float(X.output[r][j]), u = float(X.output[r][j+1]);
    X.active[r][j/2] = bf(4.f*tanh(g/4.f)/(1.f+exp(-g))*(25.f*tanh(u/25.f))*X.routes[r]);
}
KERNEL(expert_down) {
    if (s.grouped>1) return grouped<true,32/Tile>(s,groupX,rowID*64+t/32*16,LANE);
    if (s.grouped) return grouped<true,1>(s,groupX,rowID*64+t/32*16,LANE);
    float v = expert<true>(X,L.down,L.down.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(combine) {
    if (s.grouped && rowID == 0 && groupX == 0) {
        if (!t) s.routes->size = 0;
        s.routes->count[t] = 0;
    }
    uint i = groupX*128+t;
    float sum = 0;
    for (uint j=0; j<8; j++) sum += float(X.output[j][i]);
    HIST(TOK.pos).residual[1][i] = bf(sum);
}

KERNEL(head) {
    uint first = Tile*rowID, n = min(s.outputs-first,uint(Tile));
    GPU const bf *x = s.rows[s.rowsN-s.outputs+first].input[0];
    if (s.outputs == 1) {
        if (COL >= Vocab) return;
        float val = product<D>(x,s.head+COL*D,LANE);
        if (!LANE) s.logits[COL] = val;
        return;
    }
    uint i = COL*16;
    if (i>=Vocab) return;
    Product p = dense<D>(x,sizeof(Row)/2,s.head+i*D,n,16,LANE);
    for (uint u=0; u<Results; u++) {
        uint r = p.row(u,LANE), c = i+p.col(u,LANE);
        if (r < n && c < Vocab) s.logits[(first+r)*Vocab+c] = p.v[u];
    }
}

// First reduce the vocabulary in parallel. For DFlash2, finding each
// subsequent candidate only requires revisiting the last winning group.
enum { Shards = (Vocab+255)/256 };
FN uint bestIndex(float v, uint id, LOCAL float *scores, LOCAL uint *ids, uint lane) {
    uint i = lane%32;
    float peak = simd_max(v);
    uint pick = simd_min(v==peak ? id : uint(Vocab));
    if (!i) { scores[lane/32] = peak; ids[lane/32] = pick; }
    SYNC();
    peak = simd_max(i<8 ? scores[i] : -INFINITY);
    pick = simd_min(i<8 && scores[i]==peak ? ids[i] : uint(Vocab));
    SYNC();
    return pick;
}

KERNEL(logit_max) {
    SHARED float scores[8];
    SHARED uint ids[8];
    uint id = groupX*256+t;
    float v = id < Vocab ? s.logits[rowID*Vocab+id] : -INFINITY;
    uint pick = bestIndex(v,id,scores,ids,t);
    if (!t) X.winners[groupX] = pick;
}

KERNEL(argmax) {
    SHARED float scores[8];
    SHARED uint ids[8], winners[Shards];
    GPU const float *logits = s.logits+rowID*Vocab;
    for (uint i=t; i<Shards; i+=256) winners[i] = X.winners[i];
    SYNC();
    for (uint rank=0; rank<16; ++rank) {
        float peak = -INFINITY;
        uint id = Vocab;
        for (uint i=t; i<Shards; i+=256) {
            uint k = winners[i];
            if (k < Vocab && logits[k]>peak) { peak = logits[k]; id = k; }
        }
        uint winner = bestIndex(peak,id,scores,ids,t);
        if (s.op != Selector) {
            if (!t) s.result[rowID] = winner;
            return;
        }
        winner = min(winner,uint(Vocab-1));
        float high = logits[winner];
        if (!t) {
            s.dr[rowID].choices[rank] = winner;
            s.dr[rowID].scores[rank] = high;
        }
        uint group = winner/256, next = 256*group+t;
        float v = next<Vocab ? logits[next] : -INFINITY;
        if (v>high || (v==high && next<=winner)) v = -INFINITY;
        uint pick = bestIndex(v,next,scores,ids,t);
        if (!t) winners[group] = pick;
        SYNC();
    }
}
