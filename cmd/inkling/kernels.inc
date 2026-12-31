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
#define groupX grid.x
#define rowID grid.y
#define groupCount groups.x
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
#define groupX blockIdx.x
#define rowID blockIdx.y
#define groupCount gridDim.x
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
// Quantization maxima are nonnegative, so their unsigned bits have the
// same ordering. One warp reduction replaces five shuffle/compare pairs.
FN float maxMagnitude(float x) {
    return asfloat(__reduce_max_sync(0xffffffff,bits(x)));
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
// The 32-key attention tiles never straddle a physical page.
#define PAGE(local,slot,pos) s.pages[local][(slot)*s.pageCount+(pos)/InkPage].data
#define KEY(slotID,head,position) ((GPU bf *)(PAGE(s.localKV,slotID,position)+s.offset)+((head)*2*InkPage+(position)%InkPage)*128)
#define VALUE(k) ((k)+InkPage*128)
#define DK(slot,layer,pos) PAGE(!(s.feature && (layer)==1),slot,pos)[s.draftOffset[layer]+(pos)%InkPage]
#define FEATURE(slot,pos) (s.feature+((slot)*s.promptStride+(pos)%s.promptStride)*D)
#define PART(j) L.input[s.mlp ? 3 : (j)]

FN float rms(GPU const bf *x, uint lane, LOCAL float *partial) {
    float sq = 0;
    for (uint i=lane; i<D; i+=256) sq += float(x[i])*float(x[i]);
    sq = simd_sum(sq);
    if (!(lane%32)) partial[lane/32] = sq;
    SYNC();
    return rsqrt(simd_sum(lane%32<8 ? partial[lane%32] : 0.f)/D + 1.e-6f);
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
FN float4 unpack4(uint2 pair) {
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
enum { Results = 8, ResultWidth = 4 };
#else
enum { Results = 4, ResultWidth = 1 };
#endif
struct Product {
    float v[32];

    // A Metal lane owns four adjacent columns. CUDA lanes and single
    // token projections write one value at a time.
    template<typename T>
    FN void store(GPU T *dst, uint i, bool tiled = true) const {
#ifdef __METAL_VERSION__
        if (tiled) {
            *(device vec<T,4> *)dst = vec<T,4>(float4(v[i],v[i+1],v[i+2],v[i+3]));
            return;
        }
#endif
        *dst = T(v[i]);
    }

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

template<int W, bool Bank = false, bool Mx = false, uint Tiles = 1, bool GG = false, bool Screen = false>
FN Product dense(GPU const bf *x, uint stride, GPU const bf *w, uint n, uint cols, uint lane,
                 GPU const Row *rows = nullptr, GPU const uint *pairs = nullptr,
                 GPU const Expert *bank = nullptr, uint base = 0, uint tile = 0) {
    Product p = {};
#ifdef __METAL_VERSION__
    constexpr int groups = Bank && Tiles>1 ? 2 : 1;
    constexpr auto spec = mpp::tensor_ops::matmul2d_descriptor(
        16*Tiles,16*groups,32,false,true,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<spec,execution_simdgroup> mul;
    auto a = mul.template get_left_input_cooperative_tensor<bf,bf,float>();
    auto b = mul.template get_right_input_cooperative_tensor<bf,bf,float>();
    auto d = mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(a)>,remove_addrspace_t<decltype(b)>,float>();
    for (uint i=0; i<8*Tiles*groups; i++) d[i]=0;
    uint r = p.row(0,lane), c = p.col(0,lane);
    device const bf *src[2*Tiles];
    for (uint j=0; j<2*Tiles; ++j) {
        uint i = min(n-1,r+j*8);
        if constexpr (GG || Bank) src[j] = ggInput<W>(rows,pairs[i])+c;
        else src[j] = x+i*stride+c;
    }
    constexpr int unroll = groups==2 ? 2 : 4;
    #pragma clang loop unroll_count(unroll)
    for (uint k=0; k<W; k+=32) {
        #pragma unroll
        for (uint i=0; i<4*Tiles; ++i) {
            bfloat4 xv = *(device const bfloat4 *)(src[i/4*2+i%2]+k+i/2%2*16);
            for (uint u=0; u<4; u++) a[4*i+u] = xv[u];
        }
        #pragma unroll
        for (uint m=0; m<groups; ++m) {
            uint2 nv;
            float4 scales;
            uint4 mx;
            uint col = base+m*16;
            if constexpr (Bank) {
                uint index = (col*W+k*16)/16+lane;
                if constexpr (Mx) {
                    mx = ((device const uint4 *)bank->data)[index];
                    uchar2 power = ((device const uchar2 *)bank->scales)[index/32*8+r];
                    scales.xy = as_type<float2>(uint2(power)<<23);
                } else {
                    nv = ((device const uint2 *)bank->data)[index];
                    uchar4 exp = ((device const uchar4 *)bank->scales)[index/32*8+r];
                    scales = float4(as_type<half4>(ushort4(exp)<<7))*4194304.f;
                }
            }
            #pragma unroll
            for (uint h=0; h<4; h++) {
                uint i = r+(h%2)*8, j = k+(h/2)*16+c;
                bfloat4 wv;
                if constexpr (GG) {
                    uint off = ggRow<W>(col+i)*W+j;
                    for (uint u=0; u<4; ++u) wv[u] = bf(ggValue(bank->data,bank->format,off+u));
                } else if constexpr (Bank) {
                    if constexpr (Mx) {
                        uchar4 q = as_type<uchar4>(mx[h]);
                        ushort4 m = (ushort4(q&127)<<7) | (ushort4(q&128)<<8);
                        wv = bfloat4(float4(as_type<half4>(m))*(256.f*scales[h%2]));
                    } else {
                        wv = bfloat4(unpack4(nv>>(4*h))*scales[h]);
                    }
                } else if constexpr (Screen) {
                    uchar4 q = *(device const uchar4 *)((device const uchar *)w+i*W+j);
                    uint4 u = uint4(q);
                    wv = as_type<bfloat4>(ushort4(((u&127u)<<4) + 0x3800u | ((u&128u)<<8)));
                } else wv = *(device const bfloat4 *)(w+min(cols-1,i)*W+j);
                for (uint u=0; u<4; u++) b[8*(h/2*groups+m)+4*(h%2)+u] = wv[u];
            }
        }
        mul.run(a,b,d);
    }
    for (uint i=0; i<8*Tiles*groups; ++i) p.v[i]=d[(i/(8*Tiles))*8+(i/8%Tiles)*8*groups+i%8];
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
            src[z] = (const float *)rows[pair/8].bank.packed+(W == D ? 0 : pair%8*320);
        }
        const uint4 *codes = (const uint4 *)(bank->data+base*bytes)+lane;
        const uchar *sw = bank->scales+(base*steps+g*2+j%2)*(Mx ? 1 : 4);
        // Stream a decode tile's one-use weights. During prefill, adjacent
        // tiles reuse the same expert, so keep the normal cache policy.
        auto load = [](auto ptr) { return Tiles==1 ? __ldcs(ptr) : *ptr; };
        constexpr int groups = Tiles>1 ? 2 : 1;
        #pragma unroll 3
        for (uint i=0; i<steps; i++) {
            uint k = i*8;

            #pragma unroll
            for (uint z=0; z<Tiles; ++z) {
                uint lo, hi, xs;
                if constexpr (Tiles>1) {
                    const uint *block = rows[tile].bank.staged + (i*Tiles+z)*72;
                    lo = block[lane];
                    hi = block[32+lane];
                    xs = block[64+g];
                } else {
                    const uint *input = (const uint *)src[z]+j;
                    const uchar *sx = (const uchar *)src[z]+W;
                    xs = Mx ? sx[i] : ((const uint *)sx)[i];
                    lo = input[k];
                    hi = input[k+4];
                }
                #pragma unroll
                for (uint m=0; m<groups; ++m) {
                    uint v = m*steps+i;
                    uint4 chunk = load(codes+v*32);
                    uint ws = Mx ? load(sw+v*16) : load((const uint *)sw+v*16);
                    float *acc = p.v+4*(m*Tiles+z);
#define BLOCK_MMA(instruction) asm(instruction \
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};" \
    : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]) \
    : "r"(chunk.x),"r"(chunk.y),"r"(chunk.z),"r"(chunk.w),"r"(lo),"r"(hi),"r"(ws),"r"(xs))
                    if constexpr (Mx) {
                        BLOCK_MMA("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 ");
                    } else {
                        BLOCK_MMA("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 ");
                    }
#undef BLOCK_MMA
                }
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
        if (t<128) s.routes->count[t] = 0;
    }
    GPU const bf *x = s.embed + TOK.id*D;
    SHARED float partial[8];
    float scale = rms(x,t,partial);
    for (uint i=t; i<D; i+=256)
        X.blocks[0][i] = bf(float(x[i])*scale*float(s.embedNorm[i]));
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
    // Local attention reuses the same current mix for Q, K and V.
    bool shared = s.loop && !L.globalAttn && !s.mlp && !cross;
    if (shared && j) return;
    uint base = cross ? 5 : 0, n = cross ? 2 : s.blocks;
    GPU const Input &p = PART(j);
    GPU const float *q = cross ? p.message : p.query;
    SHARED float scale[5], score[5], reduce[8];
    uint warp = t/32;
    uint partial = !cross && s.mlp ? n-1 : n;
    if (warp < n) {
        float sq = 0, a = 0;
        #pragma unroll 12
        for (uint i=LANE; i<D; i+=32) {
            float v = warp==partial ? X.current[i] : float(X.blocks[base+warp][i]);
            sq += v*v;
            a += v*q[i];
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
        for (uint k=0; k<9; k++) {
            uint i = t+256*k;
            float v = b==partial ? X.current[i] : float(X.blocks[base+b][i]);
            data[k] += v*(scale[b]*prob);
        }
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
            for (uint a=j; a<(shared ? 3 : j+1); ++a) {
                (cross ? X.message[a] : X.mix[a])[i] = data[k];
                X.pair[a][i+(cross ? D : 0)] = bf(data[k]*r);
            }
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
#ifndef __METAL_VERSION__
    if (s.rowsN>=4) {
        SHARED float partial[8];
        uint j = groupX;
        const float *v = X.control[j];
        float sq = 0, y[9];
        #pragma unroll
        for (uint k=0; k<9; ++k) {
            uint c = t+256*k;
            y[k] = X.mix[j][c]*(1.f-tanh(v[c+D]))+X.message[j][c]*tanh(v[c]);
            sq += y[k]*y[k];
        }
        sq = simd_sum(sq);
        if (!LANE) partial[t/32] = sq;
        SYNC();
        float r = rsqrt(simd_sum(LANE<8 ? partial[LANE] : 0.f)/D + 1.e-6f);
        for (uint k=0; k<9; ++k) {
            uint c = t+256*k;
            X.input[j][c] = bf(y[k]*r*float(PART(j).norm[c]));
        }
        return;
    }
#endif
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
    // Reuse both projection weights across a short verification batch.
    for (uint r=0; r<s.rowsN; ++r) {
        GPU Row &x = s.rows[r];
        float a = product<64>(x.down[j],PART(j).gain+i*64,LANE);
        float b = product<64>(x.down[j],PART(j).forget+i*64,LANE);
        if (!LANE) x.mix[j][i] = x.mix[j][i]*(1.f-tanh(b)) + x.message[j][i]*tanh(a);
    }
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
    for (uint u=0; u<Results; u+=ResultWidth) {
        if (!tile && (lane || u)) continue;
        uint k = tile ? p.row(u,lane) : 0, c = tile ? p.col(u,lane) : 0;
        if (k >= n || c >= cols) continue;
        GPU Row &row = s.rows[first+k];
        GPU const Token &token = s.tokens[first+k];
        GPU History &hist = s.history[token.slot*s.tail+token.pos%s.tail];
        GPU bf *dst = Output ? hist.residual[0] : j==0 ? row.q : j==1 ? row.rel :
                      j==2 ? row.gate : j==3 ? row.sink : j<6 ? hist.kv[j-4] : row.dyn[j-6];
        p.store(dst+i+c,u,tile);
    }
}

#ifdef __METAL_VERSION__
// Full prompt projections share both matrices across four SIMD groups.
// Rows are allocated to a multiple of 64. A partial tile can write its padding.
template<int W>
FN void linearBlock(PARAM s, uint first, uint col) {
    using namespace mpp::tensor_ops;
    constexpr int stride = sizeof(Row)/2;
    constexpr auto shape = matmul2d_descriptor(64,64,W,false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    auto a = tensor(const_cast<device bf *>(s.from+first*stride),extents<int,W,64>(),array<int,2>{1,stride});
    auto b = tensor(const_cast<device bf *>(s.weights+col*W),extents<int,W,64>(),array<int,2>{1,W});
    auto v = tensor(s.dest+first*s.pitch+col,extents<int,64,64>(),array<int,2>{1,int(s.pitch)});
    op.run(a,b,v);
}
KERNEL(prompt_linear) {
    uint first = rowID*64, col = groupX*64;
    constexpr int stride = sizeof(Row)/2;
    if (s.columns<64) {
        uint c = t/32;
        for (uint a=first; a<min(s.rowsN,first+64); a+=16) {
            uint rows = min(16u,s.rowsN-a);
            if (c*16>=s.columns) return;
            Product p = dense<D>(s.from+a*stride,stride,s.weights+c*16*D,rows,s.columns-c*16,LANE);
            for (uint j=0; j<8; ++j) {
                uint i = p.row(j,LANE), k = c*16+p.col(j,LANE);
                if (i<rows && k<s.columns) s.dest[(a+i)*stride+k] = bf(p.v[j]);
            }
        }
        return;
    }
    if (s.width==D) linearBlock<D>(s,first,col);
    else linearBlock<3072>(s,first,col);
}
#endif

KERNEL(project) {
    if (s.rowsN >= Gemm) {
        uint i = groupX*128+t;
        HIST(TOK.pos).kv[i/1024][i%1024] = X.output[i/1024][i%1024];
        return;
    }
    projection<false>(s,Tile*rowID,COL,LANE);
}
KERNEL(output_proj) {
    if (s.rowsN >= Gemm) {
        uint i = groupX*128+t;
        HIST(TOK.pos).residual[0][i] = X.output[0][i];
        return;
    }
    projection<true>(s,Tile*rowID,COL,LANE);
}

KERNEL(prologue) {
    uint h = COL;
    if (h < 24) {
        float temp = L.globalAttn ? 1.f + .1f*log(max(1.f,float(TOK.pos+1)/8192.f)) : 1.f;
        // Learned scales are part of the vectors whose lengths are clipped.
        float q[4], sq = 0;
        for (uint j=0; j<4; j++) {
            uint i = h*128+LANE+j*32;
            q[j] = float(X.q[i])*float(L.qScale[i]);
            sq += q[j]*q[j];
        }
        float qs = min(1.f,sqrt(512.f)/(sqrt(simd_sum(sq))+1.e-6f));
        for (uint j=0; j<4; j++) X.q[h*128+LANE+j*32] = bf(q[j]*qs*temp);
        uint r = h*16+LANE;
        float rel = LANE<16 ? float(X.rel[r])*float(L.rScale[r]) : 0;
        float rs = min(1.f,8.f/(sqrt(simd_sum(rel*rel))+1.e-6f));
        if (LANE<16) X.rel[r] = bf(rel*rs*temp);
        return;
    }
    // Each of the remaining 16 warps prepares one key or value head.
    uint j = (h-24)/8;
    h %= 8;
    float v[4], sq = 0;
    for (uint c=0; c<4; c++) {
        uint i = h*128+c*32+LANE;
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
    GPU bf *dst = KEY(TOK.slot,h,TOK.pos);
    if (j) dst = VALUE(dst);
    for (uint c=0; c<4; c++) dst[c*32+LANE] = bf(v[c]*scale);
}

// Eight independent online softmax reductions per head. Only the first
// partition includes the learned sink in its denominator.
KERNEL(attend) {
    bool draft = s.op == QKV;
    bool spark = draft && s.feature;
    uint heads = draft && !spark ? 32 : 24;
    uint h = groupX%heads, chunk = groupX/heads;
    uint part = t/32, d = LANE*4, offset = (draft ? h/(spark ? 3 : 4) : 0)*128+d;
    uint splits = groupCount==heads || TOK.pos<SplitAt ? 1 : Splits;
    if (chunk >= splits) return;
    uint anchor = TOK.pos-rowID%8;
    uint window = spark ? (s.di==1 ? anchor : 1024u) : 2048u;
    uint n = draft ? 8+min(anchor,window) : L.globalAttn ? TOK.pos+1 : min(TOK.pos+1,1024u);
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
        } else if (draft) {
            GPU const KV &kv = DK(TOK.slot,s.di,anchor+7-lag);
            key = kv.k; value = kv.v;
        } else {
            key = KEY(TOK.slot,h/3,TOK.pos-lag);
            value = VALUE(key);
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
        GPU float *dst = X.partial[h]+chunk*130;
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
    if (!s.slices && TOK.pos < SplitAt) return;
    uint i = groupX*128+t;
    float v = 0;
    bool draft = s.op == QKV;
    uint count = s.slices ? s.slices : Splits;
    GPU const float *parts = s.slices ? s.logits+rowID*LogitStride+groupX*count*130 : X.partial[groupX];
    float peak = simd_max(LANE<count ? parts[LANE*130+128] : -INFINITY);
    float w = LANE<count ? exp(parts[LANE*130+128]-peak) : 0.f;
    float sum = simd_sum(LANE<count ? parts[LANE*130+129]*w : 0.f);
    for (uint j=0; j<count; j++) v += parts[j*130+t]*broadcast(w,j);
    if (draft) s.dr[rowID].att[i] = bf(v/sum);
    else X.attended[i] = bf(float(bf(v/sum))/(1.f+exp(-float(X.gate[i]))));
}

FN void applyResidual(PARAM s, uint row, uint i) {
    GPU Row &r = s.rows[row];
    Token token = s.tokens[row];
    GPU History *history = s.history+token.slot*s.tail;
    float sum = 0;
    for (uint k=0; k<4; k++)
        if (token.pos >= 3-k) sum += float(L.conv[2+s.mlp][4*i+k])*float(history[(token.pos+k-3)%s.tail].residual[s.mlp][i]);
    float add = float(bf((sum+float(history[token.pos%s.tail].residual[s.mlp][i]))*rsqrt(5.f)));
    GPU bf &x = r.blocks[s.blocks-1][i];
    if (s.mlp) x = bf(r.current[i]+add);
    else r.current[i] = s.boundary ? add : float(x)+add;
}

KERNEL(residual) { applyResidual(s,rowID,groupX*128+t); }

KERNEL(router) {
#ifdef __METAL_VERSION__
    if (s.rowsN>=16) {
        uint first = rowID*16, col = COL*16, n = min(16u,s.rowsN-first);
        Product p = dense<D>(s.rows[first].input[0],sizeof(Row)/2,L.router+col*D,n,16,LANE);
        for (uint i=0; i<8; ++i) {
            uint r = p.row(i,LANE);
            if (r<n) s.rows[first+r].scores[col+p.col(i,LANE)]=p.v[i];
        }
        return;
    }
#endif
    float v = product<D>(X.input[0],L.router+COL*D,LANE);
    if (!LANE) X.scores[COL] = v;
}

FN bool omitted(PARAM s, uint row) {
    uint base = s.rowsN-s.drafts;
    return s.grouped && row >= base && s.result[s.outputs+row-base]==~0u;
}

FN void selectRoutes(PARAM s, uint row, uint lane) {
    if (omitted(s,row)) return;
    float rank[4], value[4], weight = 0, sum = 0;
    uint expert = 0;
    #pragma unroll
    for (uint j=0; j<4; j++) {
        value[j] = 1.f/(1.f+exp(-s.rows[row].scores[lane+32*j]));
        rank[j] = value[j]+L.bias[lane+32*j];
    }
    // Pick all eight winners before publishing the routes. Each of
    // the first eight lanes owns one choice and its original weight.
    #pragma unroll
    for (uint k=0; k<8; ++k) {
        uint pick = 0;
        for (uint j=1; j<4; j++) if (rank[j]>rank[pick]) pick = j;
        float best = simd_max(rank[pick]);
        uint e = simd_min(rank[pick]==best ? lane+32*pick : 128u);
        float w = broadcast(value[pick],e%32);
        sum += w;
        if (lane == e%32) rank[pick] = -INFINITY;
        if (lane == k) { expert = min(e,127u); weight = w; }
    }
    if (lane>=8) return;
    s.rows[row].ids[lane] = expert;
    s.rows[row].routes[lane] = sum ? 8.f*weight/sum : 1.f;
    if (s.grouped) {
        uint offset = INC(s.routes->count[expert]);
        if (offset < Batch) {
            s.routes->pairs[expert][offset] = 8*row+lane;
            if (s.grouped==1 && offset%Tile == 0)
                s.routes->tile[INC(s.routes->size)] = offset*128+expert;
        }
    }
}

KERNEL(route) { selectRoutes(s,rowID,t); }

// Adjacent tiles of a busy expert reuse its weights from L2.
KERNEL(sort_routes) {
    uint step = Tile*s.grouped;
    uint count = (s.routes->count[t]+step-1)/step;
    SHARED uint sizes[128];
    sizes[t] = count;
    SYNC();
    uint first = 0;
    for (uint i=0; i<t; ++i) first += sizes[i];
    for (uint i=0; i<count; ++i) s.routes->tile[first+i] = step*i*128+t;
    if (t==127) s.routes->size = first+count;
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
    // Put each gate beside its corresponding up value in the same
    // thread's accumulators, so the epilogue can apply the activation.
    bool gate = bytes*(format==MX ? 1 : 2)==D;
    uint stride = gate ? 1 : 8;
    uint j = (first+lane/4*(gate ? 2 : 1))*bytes/4+k*8+lane%4, off = stride*bytes/4;
    dst[i] = make_uint4(src[j],src[j+off],src[j+4],src[j+off+4]);
    if (lane<16) {
        uint r = (first+(gate ? lane : lane/2+(lane%2)*8))*steps+k;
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

FN bf gated(float g, float u, float weight) {
    return bf(4.f*tanh(g/4.f)/(1.f+exp(-g))*(25.f*tanh(u/25.f))*weight);
}

#ifndef __METAL_VERSION__
KERNEL(pack_input) {
    if (omitted(s,rowID)) return;
    bool down = groupCount > 1;
    // The final warp can select the experts while the other warps
    // quantize the shared input. Down rows already have their routes.
    if (!down && t>=224) selectRoutes(s,rowID,LANE);
    uint width = down ? 1152 : D;
    bf *src = down ? X.active[groupX] : X.input[0];
    GPU float *dst = s.grouped ? (float *)X.bank.packed+groupX*320 : X.quant[groupX];
    if (L.up.format == MX) {
        for (uint i=t; i<width; i+=256) {
            float v = float(src[i]);
            float m = maxMagnitude(abs(v));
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
    // Keep one 16-value block per thread. The block maxima also
    // give the row maximum, so both scale trials share the same load.
    uint i = t*16;
    uint4 data[2];
    const bf *block = (const bf *)data;
    float m = 0;
    if (i < width) {
        data[0] = ((const uint4 *)src)[2*t];
        data[1] = ((const uint4 *)src)[2*t+1];
        #pragma unroll
        for (uint j=0; j<16; j++) m = max(m,abs(float(block[j])));
    }
    float peak = maxMagnitude(m);
    SHARED float partial[8];
    if (!LANE) partial[t/32] = peak;
    SYNC();
    peak = maxMagnitude(LANE < 8 ? partial[LANE] : 0.f);
    if (!t) X.outer[groupX] = peak;
    if (i >= width) return;
    float normalizer = peak ? 1536.f/peak : 1.f;
    float best = INFINITY;
    for (uint c=0; c<2; c++) {
        float scale = round8(m*(normalizer/(c ? 4.f : 6.f)));
        float inv = scale ? normalizer/scale : 0.f;
        float err = 0;
#if __CUDA_ARCH__ == 1200
        // Score the exact FP4 codes we will give the tensor cores.
        uint2 codes = make_uint2(e2(block,inv),e2(block+8,inv));
        #pragma unroll
        for (uint j=0; j<8; ++j) {
            uint v = (j<4 ? codes.x : codes.y)>>(8*(j%4));
            uint pair;
            asm("{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d},%1; cvt.rn.f16x2.e2m1x2 %0,a; }"
                : "=r"(pair) : "r"(v));
            float x = float(ashalf(pair&65535)), y = float(ashalf(pair>>16));
            err += abs(float(block[2*j])-x*scale*(peak/1536.f));
            err += abs(float(block[2*j+1])-y*scale*(peak/1536.f));
        }
#else
        float v[16];
        for (uint j=0; j<16; j++) {
            float a = float(block[j]);
            v[j] = round4(a*inv)*scale;
            err += abs(a-v[j]*(peak/1536.f));
        }
#endif
        if (err < best) {
#if __CUDA_ARCH__ == 1200
            ((uint2 *)dst)[t] = codes;
            ((uchar *)dst)[width+t] = e4(scale,scale);
#else
            for (uint j=0; j<16; j++) dst[i+j] = v[j];
#endif
            best = err;
        }
    }
}

#endif
#if __CUDA_ARCH__ == 1200
// Gather each routed row once, in the order consumed by all 144 warps.
KERNEL(gather) {
    if (rowID >= s.routes->size) return;
    uint info = s.routes->tile[rowID], e = info%128;
    uint row = groupX*4+t/32, offset = info/128+row;
    if (offset >= s.routes->count[e]) return;
    uint pair = s.routes->pairs[e][offset];
    bool up = s.op==0, mx = L.up.format==MX;
    uint width = up ? D : 1152;
    uint steps = width/(mx ? 32 : 64);
    const uint *v = s.rows[pair/8].bank.packed + (up ? 0 : pair%8*320);
    const uchar *scales = (const uchar *)v+width;
    for (uint i=LANE/8; i<steps; i+=4) {
        uint *dst = X.bank.staged+72*(4*i+row/8);
        dst[LANE%4+4*(row%8)+32*(LANE/4%2)] = v[8*i+LANE%8];
        if (!(LANE%8)) dst[64+row%8] = mx ? scales[i] : ((const uint *)scales)[i];
    }
}
#endif

template<bool Down>
FN float expert(GPU Row &x, GPU const Expert &w, uint format, uint col, uint lane) {
    const uint width = Down ? 1152 : D;
    uint route = col/D, e = x.ids[route], row = e*D+col%D;
    uint a = Down ? route : 0;
    float sum = 0;
#ifdef INK_GGUF
    if (format >= IQ) {
        GPU const bf *input = Down ? x.active[route] : x.input[0];
        row = ggRow<width>(row);
        for (uint j=lane; j<width; j+=32)
            sum += float(input[j])*ggValue(w.data,format,row*width+j);
    } else
#endif
#ifdef __METAL_VERSION__
    return simd_sum(sum);
#else
    if (format == MX) {
        for (uint j=lane; j<width; j+=32) {
            uint k = row*width+j;
            sum += x.quant[a][j]*fp8(w.data[k])*asfloat(uint(w.scales[k/32])<<23);
        }
    } else {
        #pragma unroll 6
        for (uint j=lane; j<width/2; j+=32) {
            uint k = row*(width/2)+j;
            uint pair = uint(w.data[k])*0x01001000u;
            uint h = (pair & 0x80008000u) | ((pair>>3)&0x0e000e00u);
            float2 b = __half22float2(*reinterpret_cast<__half2 *>(&h));
            float2 v = ((const float2 *)x.quant[a])[j];
            sum += (v.x*b.x+v.y*b.y)*fp8(w.scales[k/8]);
        }
        sum *= 16384.f;
    }
#endif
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
    // Metal can unroll the result scatter for the packed expert banks.
#if defined(__METAL_VERSION__) && !defined(INK_GGUF)
    constexpr uint groups = Tiles>1 ? 2 : 1;
#else
    uint groups = Tiles>1 && w->format <= MX ? 2 : 1;
#endif
    col *= groups;
    uint base = e*D+col;
    Product p =
#ifdef INK_GGUF
        w->format >= IQ ?
        dense<width,false,false,Tiles,true>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base,tile) :
#endif
        w->format == MX ?
        dense<width,true,true,Tiles>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base,tile) :
        dense<width,true,false,Tiles>(nullptr,0,nullptr,n,16,lane,s.rows,pairs,w,base,tile);
    #pragma unroll
    for (uint i=0; i<Results*Tiles*groups; i+=ResultWidth) {
        uint r = p.row(i%Results,lane)+i/Results%Tiles*Tile;
        if (r >= n) continue;
        uint pair = pairs[r];
        GPU Row &x = s.rows[pair/8];
        float v = p.v[i];
#ifdef __METAL_VERSION__
        float scale = w->format == NV ? w->amax[e]/w->denom[0] : 1.f;
        uint c = col+p.col(i%Results,lane)+i/(Results*Tiles)*16;
        // A Metal lane owns four consecutive columns or two gate/up pairs.
        bfloat4 data = bfloat4(float4(v,p.v[i+1],p.v[i+2],p.v[i+3])*scale);
        if constexpr (Down)
            *(device bfloat4 *)(x.output[pair%8]+c) = data;
        else {
            float weight = x.routes[pair%8];
            *(device bfloat2 *)(x.active[pair%8]+c/2) = bfloat2(
                gated(float(data.x),float(data.y),weight), gated(float(data.z),float(data.w),weight));
        }
#else
        float scale = w->format == NV ? x.outer[Down ? pair%8 : 0]*w->amax[e]/(w->denom[0]*1536.f) : 1.f;
        v *= scale;
        if (!Down && w->format<=MX) {
            if (i%4<2) {
                uint c = col/2+lane/4+i/(Results*Tiles)*8;
                x.active[pair%8][c] = gated(float(bf(v)),float(bf(p.v[i+2]*scale)),x.routes[pair%8]);
            }
            continue;
        }
        x.output[pair%8][col+p.col(i%Results,lane)+i/(Results*Tiles)*16] = bf(v);
#endif
    }
}

#ifdef __METAL_VERSION__
// Keep the large prompt tile out of the single-tile Metal pipeline.
KERNEL(decode_up)   { grouped<false,1>(s,rowID,groupX*64+t/32*16,LANE); }
KERNEL(decode_down) { grouped<true,1>(s,rowID,groupX*64+t/32*16,LANE); }
#endif

KERNEL(expert_up) {
    if (s.grouped>1) return grouped<false,ExpertRows/Tile>(s,rowID,groupX*64+t/32*16,LANE);
    if (Tile==8 && s.grouped) return grouped<false,1>(s,rowID,groupX*64+t/32*16,LANE);
    float v = expert<false>(X,L.up,L.up.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(activate) {
    if (omitted(s,rowID)) return;
    uint i = groupX*128+t, r = i/1152, j = (i%1152)*2;
    float g = float(X.output[r][j]), u = float(X.output[r][j+1]);
    X.active[r][j/2] = gated(g,u,X.routes[r]);
}
KERNEL(expert_down) {
    if (s.grouped>1) return grouped<true,ExpertRows/Tile>(s,rowID,groupX*64+t/32*16,LANE);
    if (Tile==8 && s.grouped) return grouped<true,1>(s,rowID,groupX*64+t/32*16,LANE);
    float v = expert<true>(X,L.down,L.down.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(combine) {
    if (s.grouped && rowID == 0 && groupX == 0) {
        if (!t) s.routes->size = 0;
        s.routes->count[t] = 0;
    }
    bool single = groupCount == D/16;
    uint row = single ? t/16 : rowID;
    uint i = single ? groupX*16+t%16 : groupX*128+t;
    float sum = 0;
    if (!omitted(s,row)) for (uint j=0; j<8; j++) sum += float(s.rows[row].output[j][i]);
    Token token = s.tokens[row];
    s.history[token.slot*s.tail+token.pos%s.tail].residual[1][i] = bf(sum);
    if (single) {
#ifdef __METAL_VERSION__
        threadgroup_barrier(mem_flags::mem_device);
#else
        SYNC();
#endif
        applyResidual(s,row,i);
    }
}

// Compact copy for speculative proposals only. Target verification always
// multiplies the original BF16 output rows over the entire vocabulary.
KERNEL(compress_head) {
#if __CUDA_ARCH__ == 1200
    for (uint k=t; k<D; k+=256) {
        uint j=k%4*4+k/32*32;
        uint off=(groupX*16+k%32/4)*D+j;
        uint4 data;
        for(uint i=0; i<4; ++i) {
            const bf *v=s.head+off+i%2*8*D+i/2*16;
            ((uint *)&data)[i]=e4(float(v[0])*256.f,float(v[1])*256.f) |
                (uint(e4(float(v[2])*256.f,float(v[3])*256.f))<<16);
        }
        ((uint4 *)s.screen)[groupX*D+k]=data;
    }
#elif defined(__METAL_VERSION__)
    for (uint j=t; j<16*D; j+=256) {
        uint i=groupX*16*D+j;
        uint v=as_type<ushort>(s.head[i]);
        uint m=clamp((v&32767u)+8u,0x3800u,0x3ff0u);
        s.screen[i]=uchar((m-0x3800u)/16 | ((v>>8)&128u));
    }
#endif
}

KERNEL(head) {
    // Put batches reading the same vocabulary rows next to each other.
    uint column = rowID*4+t/32;
    uint first = Tile*groupX, n = min(s.outputs-first,uint(Tile));
    GPU const bf *x = s.rows[s.rowsN-s.outputs+first].input[0];
    if (s.outputs == 1) {
        if (column >= Vocab) return;
        float val = product<D>(x,s.head+column*D,LANE);
        if (!LANE) s.logits[column] = val;
        return;
    }
    uint i = column*16;
    if (i>=Vocab) return;
    Product p = {};
    if (s.op==Selector && s.screen) {
#if __CUDA_ARCH__ == 1200
        const uint *src = s.rows[first].bank.staged+LANE;
        const uint4 *w = (const uint4 *)s.screen+column*D+LANE;
        #pragma unroll 4
        for (uint j=0; j<D; j+=32) {
            uint4 a = __ldcs(w+j);
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(p.v[0]),"+f"(p.v[1]),"+f"(p.v[2]),"+f"(p.v[3])
                : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(src[2*j]),"r"(src[2*j+32]));
        }
        for (uint u=0; u<4; u++) p.v[u]*=1.f/256.f;
#elif defined(__METAL_VERSION__)
        p = dense<D,false,false,1,false,true>(x,sizeof(Row)/2,(device const bf *)(s.screen+i*D),n,16,LANE);
#endif
    } else p = dense<D>(x,sizeof(Row)/2,s.head+i*D,n,16,LANE);
    for (uint u=0; u<Results; u+=ResultWidth) {
        uint r = p.row(u,LANE), c = i+p.col(u,LANE);
        if (r < n && c < Vocab) p.store(s.logits+(first+r)*LogitStride+c,u);
    }
}

// First reduce the vocabulary in parallel. For drafts, finding each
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
    float v = id < Vocab ? s.logits[rowID*LogitStride+id] : -INFINITY;
    uint pick = bestIndex(v,id,scores,ids,t);
    if (!t) X.winners[groupX] = pick;
}

KERNEL(argmax) {
    SHARED float scores[8];
    SHARED uint ids[8], winners[Shards];
    GPU const float *logits = s.logits+rowID*LogitStride;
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
