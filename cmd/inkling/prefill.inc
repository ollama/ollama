// A complete 16-query tile lives in one SIMD group. Each lane owns
// four columns in two rows. The same layout feeds QK and probability*V.
#ifdef __METAL_VERSION__
#define SHUFFLE(x,n) simd_shuffle_xor(x,ushort(n))
enum { OtherPair = 8 };
#else
#define SHUFFLE(x,n) __shfl_xor_sync(0xffffffff,x,n)
enum { OtherPair = 2 };
#endif

struct Fragment { bf x[8]; };
struct Matrix {
    float x[8];
    FN void add(Fragment a, Fragment b) {
#ifdef __METAL_VERSION__
        constexpr auto spec = mpp::tensor_ops::matmul2d_descriptor(
            16,16,32,false,true,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<spec,execution_simdgroup> mul;
        auto lhs = mul.get_left_input_cooperative_tensor<bf,bf,float>();
        auto rhs = mul.get_right_input_cooperative_tensor<bf,bf,float>();
        auto acc = mul.get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(lhs)>,remove_addrspace_t<decltype(rhs)>,float>();
        for (uint i=0; i<8; ++i) { lhs[i] = a.x[i]; rhs[i] = b.x[i]; acc[i] = x[i]; lhs[i+8] = rhs[i+8] = bf(0); }
        mul.run(lhs,rhs,acc);
        for (uint i=0; i<8; ++i) x[i] = acc[i];
#else
        const uint *u = (const uint *)a.x, *v = (const uint *)b.x;
        #pragma unroll
        for (uint h=0; h<4; h+=2) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(x[h]),"+f"(x[h+1]),"+f"(x[h+4]),"+f"(x[h+5])
                : "r"(u[0]),"r"(u[2]),"r"(u[1]),"r"(u[3]),"r"(v[h]),"r"(v[h+1]));
        }
#endif
    }
};

FN uint tileColumn(uint lane, uint j) {
#ifdef __METAL_VERSION__
    return (lane%2+lane/8%2*2)*4+j;
#else
    return lane%4*2+j%2+j/2*8;
#endif
}

KERNEL(relative_bias) {
    uint head = groupX/2, lag = (groupX%2)*512+t;
    GPU bf *dst = (GPU bf *)X.quant;
    float y[4] = {};
    for (uint i=0; i<16; ++i) {
        float r = float(X.rel[head*16+i]);
        for (uint j=0; j<4; ++j) y[j] += r*float(L.relative[i*1024+lag+128*j]);
    }
    for (uint j=0; j<4; ++j) dst[head*1024+lag+128*j] = bf(y[j]);
}

KERNEL(prefill) {
    uint first = TOK.first, limit = first+TOK.count, h = groupX, off = h/3*128;
#ifdef __METAL_VERSION__
    uint g = t/2%4+t/16*4;
#else
    uint g = t/4;
#endif
    Token base = s.tokens[first];
    uint end = base.pos+TOK.count;
    // Anchor the reduction to the sequence, even when a partial tile
    // starts in the middle of a block or ends in the logits section.
    uint begin = L.globalAttn || base.pos<1024 ? 0 : (base.pos & ~15u)-1023;
    GPU KV *cache = s.cache+base.slot*s.stride;
    Fragment q[8];
    Matrix result[8] = {};
    float peak[2], sum[2] = {1.f,1.f};
    #pragma unroll
    for (uint r=0; r<2; ++r) {
        GPU const Row &x = s.rows[min(first+g+8*r,limit-1)];
        peak[r] = float(x.sink[h]);
        for (uint d=0; d<8; ++d)
            for (uint j=0; j<4; ++j) q[d].x[4*r+j] = x.q[h*128+d*16+tileColumn(t,j)];
    }
    for (uint pos=begin; pos<end; pos+=16) {
        Matrix scores = {};
        #pragma unroll
        for (uint d=0; d<8; ++d) {
            Fragment key;
            for (uint r=0; r<2; ++r) {
                GPU const bf *k = cache[min(pos+g+8*r,end-1)%s.stride].k+off+16*d;
                for (uint j=0; j<4; ++j) key.x[4*r+j] = k[tileColumn(t,j)];
            }
            scores.add(q[d],key);
        }
        Fragment prob;
        #pragma unroll
        for (uint r=0; r<2; ++r) {
            uint row = g+8*r, query = base.pos+row;
            GPU const bf *bias = (GPU const bf *)s.rows[min(first+row,limit-1)].quant;
            float high = peak[r];
            for (uint j=0; j<4; ++j) {
                uint lag = query-(pos+tileColumn(t,j));
                float a = scores.x[4*r+j]*rsqrt(128.f);
                if (lag<1024) a += float(bias[h*1024+lag]);
                else if (!L.globalAttn || lag>query) a = -INFINITY;
                scores.x[4*r+j] = a;
                high = max(high,a);
            }
            high = max(high,SHUFFLE(high,1));
            high = max(high,SHUFFLE(high,OtherPair));
            float keep = exp(peak[r]-high), den = 0;
            for (uint j=0; j<4; ++j) {
                float p = exp(scores.x[4*r+j]-high);
                den += p;
                prob.x[4*r+j] = bf(p);
                for (uint d=0; d<8; ++d) result[d].x[4*r+j] *= keep;
            }
            den += SHUFFLE(den,1);
            den += SHUFFLE(den,OtherPair);
            sum[r] = sum[r]*keep+den;
            peak[r] = high;
        }
        #pragma unroll
        for (uint d=0; d<8; ++d) {
            Fragment value;
            for (uint j=0; j<4; ++j) {
                GPU const bf *v = cache[min(pos+tileColumn(t,j),end-1)%s.stride].v+off+16*d+g;
                value.x[j] = v[0];
                value.x[j+4] = v[8];
            }
            result[d].add(prob,value);
        }
    }
    for (uint r=0; r<2; ++r) {
        uint row = first+g+8*r;
        if (row>=limit) continue;
        GPU Row &x = s.rows[row];
        for (uint d=0; d<8; ++d) for (uint j=0; j<4; ++j) {
            uint i = h*128+16*d+tileColumn(t,j);
            x.attended[i] = bf(float(bf(result[d].x[4*r+j]/sum[r]))/(1.f+exp(-float(x.gate[i]))));
        }
    }
}

// Every slot continues on its own rings, including after a rewind.
template<typename T>
FN void copyRow(GPU T &dst, GPU const T &src, uint lane) {
    for (uint i=lane; i<sizeof(T)/sizeof(uint); i+=256)
        ((GPU uint *)&dst)[i] = ((GPU const uint *)&src)[i];
}

KERNEL(replicate) {
    uint slot = groupX, pos = TOK.pos;
    if (!(s.followers[slot/32] & (1u<<(slot%32)))) return;
    if (s.op == ContextKV) {
        for (uint i=0; i<5; ++i) copyRow(DK(slot,i,pos), DK(TOK.slot,i,pos), t);
    } else {
        copyRow(s.history[slot*s.tail+pos%s.tail], HIST(pos), t);
        copyRow(s.cache[slot*s.stride+pos%s.stride], CACHE(pos), t);
    }
}
