// Decode the on-disk GGML blocks. Dense matrices use this once at load.
// Routed experts stay packed and decode in registers on the GPU.
#if defined(__METAL_VERSION__)
#define GG inline
#elif defined(__CUDACC__)
#define GG __device__ __forceinline__
#else
#define GG inline
#endif

GG float ggHalf(GPU const uchar *p) {
#ifdef __METAL_VERSION__
    return float(as_type<half>(ushort(p[0] | (p[1]<<8))));
#elif defined(__CUDACC__)
    return __half2float(__ushort_as_half(p[0] | (p[1]<<8)));
#else
    _Float16 v;
    memcpy(&v,p,2);
    return float(v);
#endif
}

GG float ggValue(GPU const uchar *data, uint fmt, uint i) {
    if (fmt < Q4K) {
        GPU const uchar *b = data+(i/32)*(fmt==Q8 ? 34 : fmt==Q5 ? 22 : 18);
        float d = ggHalf(b);
        uint j = i%32;
        if (fmt==Q8) return d*float((signed char)b[2+j]);
        uint q = (b[(fmt==Q5 ? 6 : 2)+j%16]>>(4*(j/16)))&15;
        if (fmt==Q5) {
            // The 32 high bits precede the two packed halves.
            q |= ((b[2+j/8]>>(j%8))&1)<<4;
            return d*(int(q)-16);
        }
        if (fmt==Q4) return d*(int(q)-8);
        const int levels[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        return d*levels[q];
    }
    uint j = i%256;
    if (fmt==Q6K) {
        GPU const uchar *b = data+i/256*210;
        uint sub = j%128/32, col = j%32;
        uint lo = b[j/128*64+sub%2*32+col]>>(sub/2*4);
        uint hi = b[128+j/128*32+col]>>(sub*2);
        int q = int((lo&15)|((hi&3)<<4))-32;
        return ggHalf(b+208)*float((signed char)b[192+j/16])*q;
    }
    // Q4_K and Q5_K share eight pairs of six-bit scale and minimum.
    GPU const uchar *b = data+i/256*(fmt==Q5K ? 176 : 144);
    GPU const uchar *s = b+4;
    uint g = j/32;
    uint scale = g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
    uint low = g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
    uint q = (b[(fmt==Q5K ? 48 : 16)+g/2*32+j%32]>>(4*(g%2)))&15;
    if (fmt==Q5K) q |= ((b[16+j%32]>>g)&1)<<4;
    return ggHalf(b)*float(scale*q)-ggHalf(b+2)*float(low);
}
#undef GG
