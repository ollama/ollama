// DFlash2 sees the target residual entering visits 5, 23 and 41, plus
// the final normalized row. Draft KV is indexed by absolute target
// position just like the target's rings. No speculative tail is visible.
#define DR s.dr[rowID]
#define DL s.draft->layers[s.di]
#define DK(slot,layer,pos) s.draftCache[((slot)*5+(layer))*s.draftStride+(pos)%s.draftStride]

KERNEL(capture) {
    for (uint i=t; i<D; i+=128)
        DR.taps[s.di*D+i] = s.di == 3 ? X.input[0][i] : bf(X.blocks[s.blocks-1][i]);
}

#ifdef __METAL_VERSION__
KERNEL(draft_linear) {
    uint col = COL*16, first = rowID*Tile, n = min(s.rowsN-first,uint(Tile));
    uint stride = sizeof(DraftRow)/2;
    GPU const bf *x = s.from+first*stride, *w = s.weights+col*s.width;
    Product p = s.width == D ? dense<D>(x,stride,w,n,16,LANE) :
                s.width == 4096 ? dense<4096>(x,stride,w,n,16,LANE) :
                s.width == 6912 ? dense<6912>(x,stride,w,n,16,LANE) :
                                  dense<4*D>(x,stride,w,n,16,LANE);
    for (uint i=0; i<Results; i++) {
        uint r = p.row(i,LANE);
        if (r<n) s.dest[(first+r)*stride+col+p.col(i,LANE)] = bf(p.v[i]);
    }
}
#endif

KERNEL(draft_norm) {
    SHARED float partial[8];
    if (!s.op) {
        GPU const bf *x = s.embed+TOK.id*D;
        float scale = rms(x,t,partial);
        for (uint i=t; i<D; i+=256) DR.h[i] = bf(float(x[i])*scale*float(s.embedNorm[i]));
        SYNC();
    }
    GPU const bf *w = s.op == ContextFC ? s.draft->hidden :
                      s.op == Selector ? s.draft->norm : DL.norm[s.mlp];
    float scale = rms(DR.h,t,partial);
    for (uint i=t; i<D; i+=256) {
        DR.normalized[i] = bf(float(DR.h[i])*scale*float(w[i]));
        if (s.op == Selector) X.input[0][i] = DR.normalized[i];
    }
}

// The two-tap convolution resets at the start of every proposal block.
KERNEL(draft_conv) {
    uint i = groupX*128+t;
    bool post = s.op != Taps;
    float sum = 0;
    for (uint k=0; k<2 && k<=rowID%8; k++) {
        GPU DraftRow &a = s.dr[rowID-k];
        float x = float(post ? a.out[i] : a.normalized[i]);
        uint j = 2*uint(post)+k;
        sum += x*(float(DL.base[s.mlp][j*D+i])+float(DR.dynamic[j*144+i/16]));
    }
    if (post) DR.h[i] = bf(float(DR.h[i])+sum);
    else DR.conv[i] = bf(sum);
}

KERNEL(draft_rope) {
    bool context = s.op == ContextKV, query = !context && groupX>=8;
    uint layer = context ? groupX/8 : s.di;
    GPU const DraftLayer &l = s.draft->layers[layer];
    uint off = 128*(query ? groupX-8 : groupX%8);
    GPU bf *x = (context ? DR.ctx[layer][0] : query ? DR.q : DR.k)+off;
    GPU bf *dst = context ? DK(TOK.slot,layer,TOK.pos).k+off : x;
    if (context) for (uint i=t; i<128; i+=32)
        DK(TOK.slot,layer,TOK.pos).v[off+i] = DR.ctx[layer][1][off+i];
    GPU const bf *w = query ? l.qn : l.kn;
    float sq = 0;
    for (uint i=t; i<128; i+=32) sq += float(x[i])*float(x[i]);
    float scale = rsqrt(simd_sum(sq)/128.f+1.e-6f);
    for (uint i=t; i<64; i+=32) {
        float phase = float(TOK.pos)*exp2(-float(i)*(13.28771238f/64.f));
        float a = float(x[i])*scale*float(w[i]), b = float(x[i+64])*scale*float(w[i+64]);
        dst[i] = bf(a*cos(phase)-b*sin(phase));
        dst[i+64] = bf(b*cos(phase)+a*sin(phase));
    }
}

KERNEL(draft_gate) {
    uint i = groupX*128+t;
    float g = float(DR.gate[i]);
    DR.gate[i] = bf(g*float(DR.up[i])/(1.f+exp(-g)));
}

// Rescore the top 16 candidates with the selected predecessor. The
// softcap is monotonic, so greedy selection can use the raw score.
KERNEL(draft_choose) {
    uint start = rowID*8;
    uint prev = s.tokens[start].id;
    SHARED float logits[16];
    float confidence=1.f;
    if (!t) s.result[start] = prev;
    for (uint i=1; i<8; ++i) {
        GPU const DraftRow &z = s.dr[start+i];
        uint k = t/32, id = z.choices[k];
        float score = 0;
        for (uint j=LANE; j<256; j+=32)
            score += float(z.selector[j])*float(s.draft->pred[prev*256+j])*float(s.draft->succ[id*256+j]);
        score = simd_sum(score);
        if (!LANE) logits[k] = z.scores[k]+score;
        SYNC();
        float best = simd_max(LANE<16 ? logits[LANE] : -INFINITY);
        uint pick = simd_min(LANE<16 && logits[LANE]==best ? LANE : 16u);
        prev = z.choices[min(pick,15u)];
        // A low-probability tail rarely survives verification. Exclude it
        // from expert dispatch and mark the first omitted proposal invalid.
        float w = LANE<16 ? exp(30.f*(tanh(logits[LANE]/30.f)-tanh(best/30.f))) : 0.f;
        confidence /= simd_sum(w);
        if (!t) {
            s.tokens[start+i].id = prev;
            s.result[start+i] = confidence>=0.32f || i==1 ? prev : ~0u;
        }
        SYNC();
    }
}
