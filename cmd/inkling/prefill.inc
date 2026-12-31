// A complete 16-query tile lives in one SIMD group. Each lane owns
// four columns in two rows. The same layout feeds QK and probability*V.
#ifdef __METAL_VERSION__
#define SHUFFLE(x,n) simd_shuffle_xor(x,ushort(n))
enum { OtherPair = 8 };
#else
#define SHUFFLE(x,n) __shfl_xor_sync(0xffffffff,x,n)
enum { OtherPair = 2 };
#endif

#ifndef __METAL_VERSION__
struct Fragment { bf x[8]; };
struct Matrix {
    float x[8];
    FN void add(Fragment a, Fragment b) {
        const uint *u = (const uint *)a.x, *v = (const uint *)b.x;
        #pragma unroll
        for (uint h=0; h<4; h+=2) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(x[h]),"+f"(x[h+1]),"+f"(x[h+4]),"+f"(x[h+5])
                : "r"(u[0]),"r"(u[2]),"r"(u[1]),"r"(u[3]),"r"(v[h]),"r"(v[h+1]));
        }
    }
};
#endif

FN uint tileColumn(uint lane, uint j) {
#ifdef __METAL_VERSION__
    return (lane%2+lane/8%2*2)*4+j;
#else
    return lane%4*2+j%2+j/2*8;
#endif
}

KERNEL(relative_bias) {
    uint head = groupX/2, lag = (groupX%2)*512+t*4;
    if (lag>TOK.pos) return;
    GPU bf *dst = (GPU bf *)X.quant;
    float y[4] = {};
    for (uint i=0; i<16; ++i) {
        float r = float(X.rel[head*16+i]);
        for (uint j=0; j<4; ++j) y[j] += r*float(L.relative[i*1024+lag+j]);
    }
    for (uint j=0; j<4; ++j) dst[head*1024+lag+j] = bf(y[j]);
}

#ifndef __METAL_VERSION__
// Load each KV tile once for its three query heads. The extra eight
// entries per row keep 16-byte matrix loads in distinct shared banks.
struct KvPage {
    bf k[16][136], v[16][136];

    FN Fragment read(bool value, uint d, uint lane) {
        const bf *a = value ? &v[lane%16][lane/16*8] :
                              &k[lane%8+lane/16*8][lane/8%2*8];
        uint ptr = __cvta_generic_to_shared(a+16*d);
        Fragment out;
        uint *w = (uint *)out.x;
        if (value)
            asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]) : "r"(ptr));
        else
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]) : "r"(ptr));
        return out;
    }
};
#endif

KERNEL(prefill) {
    uint first = TOK.first, limit = first+TOK.count;
#ifdef __METAL_VERSION__
    uint g = t/2%4+t/16*4, h = groupX%24;
#else
    uint g = LANE/4+(t/96)*16, h = groupX%8*3+t/32%3;
    SHARED KvPage stage[2][2];
#endif
    Token base = s.tokens[first];
    uint end = base.pos+TOK.count;
    // Anchor the reduction to the sequence, even when a partial tile
    // starts in the middle of a block or ends in the logits section.
    uint begin = L.globalAttn || base.pos<1024 ? 0 : (base.pos & ~15u)-1023;
#ifdef __METAL_VERSION__
    // The KV rings are rounded to whole pages so these views never wrap.
    using namespace mpp::tensor_ops;
    constexpr auto dot = matmul2d_descriptor(16,32,128,false,true,false);
    constexpr auto mix = matmul2d_descriptor(16,128,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot,execution_simdgroup> qk;
    matmul2d<mix,execution_simdgroup> pv;
    auto q = tensor(s.rows[first].q+128*h,extents<int,128,16>(),array<int,2>{1,int(sizeof(Row)/2)});
    auto page = [](device bf *v) { return tensor(v,extents<int,128,32>(),array<int,2>{1,128}); };
    auto prob = pv.get_left_input_cooperative_tensor<bf,bf,float>();
    auto acc = pv.get_destination_cooperative_tensor<remove_addrspace_t<decltype(prob)>,decltype(page(nullptr)),float>();
    for (uint i=0; i<64; i++) acc[i]=0;

#else
    Fragment q[8];
    Matrix result[8] = {};
#endif
    constexpr uint Keys=32;
    begin &= ~31u;
    // A key page always belongs to the same reduction, even when the
    // accepted draft length moves the verification block across a page.
    uint slice = groupX/(Tile==8 ? 8 : 24);
    uint step = max(1u,s.slices)*Keys;
    if (s.slices) begin += ((slice+32-begin/Keys%32)%32)*Keys;
    float peak[2], sum[2]={slice ? 0.f : 1.f,slice ? 0.f : 1.f};
    for (uint r=0; r<2; ++r) {
        GPU const Row &x = s.rows[min(first+g+8*r,limit-1)];
        peak[r] = float(x.sink[h]);
#ifndef __METAL_VERSION__
        for (uint d=0; d<8; ++d)
            for (uint j=0; j<4; ++j) q[d].x[4*r+j] = x.q[h*128+d*16+tileColumn(t,j)];
#endif
    }
#ifndef __METAL_VERSION__
    // The cache is page-aligned. Fetch the next 32 keys and values
    // while the six warps compute on the previous page.
    auto fetch = [&](uint pos, uint parity) {
        if (pos<end) {
            auto page = stage[parity];
            const bf *kv = KEY(base.slot,h/3,pos);
            for (uint i=t; i<512; i+=blockDim.x) {
                uint r = i/16%16, c = (i%16)*8, off=min(i/16,end-pos-1)*128+c;
                uint k = __cvta_generic_to_shared(&page[i/256].k[r][c]);
                uint v = __cvta_generic_to_shared(&page[i/256].v[r][c]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(k), "l"(kv+off));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(v), "l"(VALUE(kv)+off));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    uint parity=0;
    fetch(begin,parity);
#endif
    for (uint pos=begin; pos<end; pos+=step) {
#ifdef __METAL_VERSION__
        device bf *kv = KEY(base.slot,h/3,pos);
        auto k=page(kv);
        auto scores=qk.get_destination_cooperative_tensor<decltype(q),decltype(k),float>();
        qk.run(q,k,scores);
#else
        SYNC();
        fetch(pos+step,1-parity);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        SYNC();
        auto page = stage[parity];
        parity=1-parity;
        Matrix scores[2] = {};
        #pragma unroll
        for (uint d=0; d<8; ++d) for (uint i=0; i<2; ++i)
            scores[i].add(q[d],page[i].read(false,d,LANE));
        Fragment prob[2];
#endif
        #pragma unroll
        for (uint r=0; r<2; ++r) {
            uint row = g+8*r, query = base.pos+row;
            GPU const bf *bias = (GPU const bf *)s.rows[min(first+row,limit-1)].quant;
            float high = peak[r];
            float logits[Keys/4];
            #pragma unroll
            for (uint j=0; j<Keys/4; ++j) {
                uint lag = query-(pos+16*(j/4)+tileColumn(t,j%4));
#ifdef __METAL_VERSION__
                float a = scores[8*(j/4)+4*r+j%4]*rsqrt(128.f);
#else
                float a = scores[j/4].x[4*r+j%4]*rsqrt(128.f);
#endif
                if (lag<1024) a += float(bias[h*1024+lag]);
                else if (!L.globalAttn || lag>query) a = -INFINITY;
                logits[j] = a;
                high = max(high,a);
            }
            high = max(high,SHUFFLE(high,1));
            high = max(high,SHUFFLE(high,OtherPair));
            float keep = exp(peak[r]-high), den = 0;
            for (uint j=0; j<Keys/4; ++j) {
                float p = exp(logits[j]-high);
                den += p;
#ifdef __METAL_VERSION__
                prob[8*(j/4)+4*r+j%4] = bf(p);
#else
                prob[j/4].x[4*r+j%4] = bf(p);
#endif
            }
#ifdef __METAL_VERSION__
            if (simd_any(high > peak[r]))
#else
            if (__any_sync(0xffffffff,high > peak[r]))
#endif
            for (uint d=0; d<8; ++d) for (uint j=0; j<4; ++j)
#ifdef __METAL_VERSION__
                acc[d*8+4*r+j] *= keep;
#else
                result[d].x[4*r+j] *= keep;
#endif
            den += SHUFFLE(den,1);
            den += SHUFFLE(den,OtherPair);
            sum[r] = sum[r]*keep+den;
            peak[r] = high;
        }
#ifdef __METAL_VERSION__
        auto v=page(VALUE(kv));
        pv.run(prob,v,acc);
#else
        #pragma unroll
        for (uint d=0; d<8; ++d) for (uint i=0; i<2; ++i)
            result[d].add(prob[i],page[i].read(true,d,LANE));
#endif
    }
    for (uint r=0; r<2; ++r) {
        uint row = first+g+8*r;
        if (row>=limit) continue;
        GPU Row &x = s.rows[row];
        for (uint d=0; d<8; ++d) for (uint j=0; j<4; ++j) {
            uint i = h*128+16*d+tileColumn(t,j);
#ifdef __METAL_VERSION__
            float v=acc[8*d+4*r+j];
#else
            float v=result[d].x[4*r+j];
#endif
            if (s.slices) {
                // A verify row's logits are scratch until the final layer.
                static_assert(24*32*130 <= LogitStride, "attention workspace");
                GPU float *part = s.logits+row*LogitStride+(h*s.slices+slice)*130;
                part[i%128] = v;
                if (!(i%128)) { part[128] = peak[r]; part[129] = sum[r]; }
            } else x.attended[i] = bf(float(bf(v/sum[r]))/(1.f+exp(-float(x.gate[i]))));
        }
    }
}

// Every slot continues on its own rings, including after a rewind.
template<typename T>
FN void copyRow(GPU T &dst, GPU const T &src, uint lane) {
    for (uint i=lane; i<sizeof(T)/sizeof(uint); i+=256)
        ((GPU uint *)&dst)[i] = ((GPU const uint *)&src)[i];
}

// Seed the three convolution taps before a prompt, then keep its suffix.
KERNEL(transfer_history) {
    Token first = s.tokens[TOK.slotFirst];
    uint pos = first.pos, slot = first.slot;
    if (groupCount == 3) {
        if (pos <= groupX) return;
        pos -= 1+groupX;
        copyRow(s.history[slot*s.tail+pos%s.tail], s.saved[slot*InkTail+pos%InkTail], t);
    } else if (groupX<TOK.slotCount) {
        pos += TOK.slotCount-1-groupX;
        copyRow(s.saved[slot*InkTail+pos%InkTail], s.history[slot*s.tail+pos%s.tail], t);
    }
}

KERNEL(replicate) {
    uint slot = groupX, pos = TOK.pos;
    if (!(s.followers[slot/32] & (1u<<(slot%32)))) return;
    if (s.op == ContextKV) {
        for (uint i=0; i<s.draft->count; ++i) copyRow(DK(slot,i,pos), DK(TOK.slot,i,pos), t);
        if (s.feature && s.rowsN-rowID <= 1+InkRewind)
            for (uint i=t; i<D; i+=256) FEATURE(slot,pos)[i] = FEATURE(TOK.slot,pos)[i];
    } else {
        // Followers only need the part of each window they can still
        // read after the largest permitted rewind.
        uint remaining = s.rowsN-rowID;
        if (!L.globalAttn && remaining > 1024+InkRewind) return;
        if (remaining <= 3+InkRewind)
            copyRow(s.saved[slot*InkTail+pos%InkTail], HIST(pos), t);
        for (uint h=t/64; h<8; h+=4) {
            GPU bf *dst = KEY(slot,h,pos), *src = KEY(TOK.slot,h,pos);
            for (uint i=t%64; i<128; i+=64) {
                dst[i] = src[i];
                VALUE(dst)[i] = VALUE(src)[i];
            }
        }
    }
}
