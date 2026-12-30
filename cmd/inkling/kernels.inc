// Inkling 2 Mini, fixed shapes. One workgroup row per input token, one
// SIMD group per dot product. Both devices use 32 lanes.
#ifdef __METAL_VERSION__
#define FN inline
#define SHARED threadgroup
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
#define FN __device__ __forceinline__
#define SHARED __shared__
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
#define HIST(posn) s.history[TOK.slot*Tail+((posn)%Tail)]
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

// Read each dense weight once for up to four tokens. The one-token
// path retains the same reduction order as the tiled path.
struct Products { float v[4]; };
template<int W>
FN Products dense(GPU const Row *x, uint input, GPU const bf *w, uint n, uint lane) {
    Products p = {};
#ifdef __METAL_VERSION__
    if (n>1) {
        for (uint i=lane; i<W/4; i+=32) {
            float4 b = float4(((GPU const bfloat4 *)w)[i]);
            #pragma unroll
            for (uint j=0; j<4; j++) if (j<n) {
                GPU const bf *a = W==D ? x[j].input[input] : x[j].attended;
                p.v[j] += dot(float4(((GPU const bfloat4 *)a)[i]),b);
            }
        }
        for (uint j=0; j<n; j++) p.v[j] = simd_sum(p.v[j]);
        return p;
    }
#endif
    p.v[0] = product<W>(W==D ? x->input[input] : x->attended,w,lane);
    return p;
}

KERNEL(start) {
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
    uint j = COL/64, i = COL%64;
    float v = product<2*D>(X.pair[j],PART(j).down+i*2*D,LANE);
    if (!LANE) X.down[j][i] = bf(v);
}

KERNEL(control) {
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
KERNEL(project) {
    uint i = COL, j = i<3072 ? 0 : i<3456 ? 1 : i<6528 ? 2 : i<6552 ? 3 :
                      i<8600 ? 4+(i-6552)/1024 : 6+(i-8600)/32;
    const uint base[8] = {0,3072,3456,6528,6552,7576,8600,8632};
    i -= base[j];
    uint part = (j<4 || !(s.loop || L.globalAttn)) ? 0 : 1+j%2;
    uint first = Tile*rowID, n = min(s.rowsN-first,uint(Tile));
    Products p = dense<D>(s.rows+first,part,L.proj[j]+i*D,n,LANE);
    if (!LANE) for (uint k=0; k<n; k++) {
        GPU Row &x = s.rows[first+k];
        GPU const Token &token = s.tokens[first+k];
        GPU bf *dst = j==0 ? x.q : j==1 ? x.rel : j==2 ? x.gate : j==3 ? x.sink :
                      j<6 ? s.history[token.slot*Tail+token.pos%Tail].kv[j-4] : x.dyn[j-6];
        dst[i] = bf(p.v[k]);
    }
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
    uint h = groupX%24, chunk = groupX/24, part = t/32, d = LANE*4, offset = h/3*128+d;
    uint splits = TOK.pos < 256 ? 1 : 16;
    if (chunk >= splits) return;
    uint n = L.globalAttn ? TOK.pos+1 : min(TOK.pos+1,1024u);
    float peak = float(X.sink[h]), sum = (part || chunk) ? 0.f : 1.f;
    float values[4] = {0}, q[4];
    for (uint c=0; c<4; c++) q[c] = float(X.q[h*128+d+c]);
    for (uint lag=chunk*8+part; lag<n; lag+=8*splits) {
        GPU const KV &kv = CACHE(TOK.pos-lag);
        float dot = 0;
        for (uint c=0; c<4; c++) dot += q[c]*float(kv.k[offset+c]);
        float score = simd_sum(dot)*rsqrt(128.f);
        if (lag < 1024) {
            float a = LANE < 16 ? float(X.rel[h*16+LANE])*float(L.relative[LANE*1024+lag]) : 0.f;
            score += float(bf(simd_sum(a)));
        }
        float next = max(peak,score), keep = exp(peak-next), weight = exp(score-next);
        for (uint c=0; c<4; c++) values[c] = values[c]*keep + weight*float(kv.v[offset+c]);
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
        X.attended[i] = bf(float(bf(values[c]/sum))/(1.f+exp(-float(X.gate[i]))));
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

KERNEL(output_proj) {
    uint first = Tile*rowID, n = min(s.rowsN-first,uint(Tile));
    Products p = dense<3072>(s.rows+first,0,L.out+COL*3072,n,LANE);
    if (!LANE) for (uint k=0; k<n; k++) {
        GPU const Token &token = s.tokens[first+k];
        s.history[token.slot*Tail+token.pos%Tail].residual[0][COL] = bf(p.v[k]);
    }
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
        if (t == 0) X.ids[k] = min(e,127u); // bound non-finite scores before accessing the bank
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
KERNEL(pack_input) {
    bool down = groupCount > 1;
    uint width = down ? 1152 : D;
    GPU bf *src = down ? X.active[groupX] : X.input[0];
    GPU float *dst = X.quant[groupX];
    if (L.format == MX) {
        for (uint i=t; i<width; i+=256) {
            float v = float(src[i]);
            float m = simd_max(abs(v));
            float scale = m ? exp2(ceil(log2(m/448.f))) : 1.f;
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
            for (uint j=0; j<16; j++) dst[i+j] = v[j];
            best = err;
        }
    }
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

template<bool Down>
FN float expert(GPU Row &x, GPU const Expert &w, uint format, uint col, uint lane) {
    const uint width = Down ? 1152 : D;
    uint route = col/D, e = x.ids[route], row = e*D+col%D;
    uint a = Down ? route : 0;
    float sum = 0;
    if (format >= IQ) {
        const int levels[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        GPU const bf *input = Down ? x.active[route] : x.input[0];
        if (!Down) row = e*D + (col%2)*1152 + (col%D)/2;
        for (uint j=lane; j<width; j+=32) {
            GPU const uchar *b = w.data+(row*(width/32)+j/32)*(format == IQ ? 18 : 34);
            float scale = float(ashalf(*(GPU const unsigned short *)b));
            uint code = (b[2+lane%16] >> (lane>=16 ? 4 : 0))&15;
            float value = format == IQ ? float(levels[code]) : float((signed char)b[2+lane]);
            sum += float(input[j])*value*scale;
        }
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

KERNEL(expert_up) {
    float v = expert<false>(X,L.up,L.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(activate) {
    uint i = groupX*128+t, r = i/1152, j = (i%1152)*2;
    float g = float(X.output[r][j]), u = float(X.output[r][j+1]);
    X.active[r][j/2] = bf(4.f*tanh(g/4.f)/(1.f+exp(-g))*(25.f*tanh(u/25.f))*X.routes[r]);
}
KERNEL(expert_down) {
    float v = expert<true>(X,L.down,L.format,COL,LANE);
    if (!LANE) X.output[COL/D][COL%D] = bf(v);
}
KERNEL(combine) {
    uint i = groupX*128+t;
    float sum = 0;
    for (uint j=0; j<8; j++) sum += float(X.output[j][i]);
    HIST(TOK.pos).residual[1][i] = bf(sum);
}

KERNEL(head) {
    if (COL >= Vocab) return;
    uint first = Tile*rowID, n = min(s.outputs-first,uint(Tile));
    Products p = dense<D>(s.rows+s.rowsN-s.outputs+first,0,s.head+COL*D,n,LANE);
    if (!LANE) for (uint k=0; k<n; k++) s.logits[(first+k)*Vocab+COL] = p.v[k];
}

KERNEL(argmax) {
    float peak = -INFINITY;
    uint id = Vocab;
    for (uint i=t; i<Vocab; i+=256) {
        float v = s.logits[rowID*Vocab+i];
        if (v>peak) { peak = v; id = i; }
    }
    SHARED float scores[8];
    SHARED uint ids[8];
    float high = simd_max(peak);
    uint pick = simd_min(peak==high ? id : uint(Vocab));
    if (!LANE) { scores[t/32] = high; ids[t/32] = pick; }
    SYNC();
    if (t>=32) return;
    high = simd_max(t<8 ? scores[t] : -INFINITY);
    pick = simd_min(t<8 && scores[t]==high ? ids[t] : uint(Vocab));
    if (!t) s.result[rowID] = pick;
}
