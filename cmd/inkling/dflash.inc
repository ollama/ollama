// Both drafts see the target residual entering visits 5, 23 and 41, plus
// the final normalized row. Draft KV is indexed by absolute target
// position just like the target's rings. No speculative tail is visible.
#define DR s.dr[rowID]
#define DL s.draft->layers[s.di]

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
                s.width == 3072 ? dense<3072>(x,stride,w,n,16,LANE) :
                s.width == 4096 ? dense<4096>(x,stride,w,n,16,LANE) :
                s.width == 6912 ? dense<6912>(x,stride,w,n,16,LANE) :
                                  dense<4*D>(x,stride,w,n,16,LANE);
    for (uint i=0; i<Results; i+=ResultWidth) {
        uint r = p.row(i,LANE);
        if (r<n) p.store(s.dest+(first+r)*stride+col+p.col(i,LANE),i);
    }
}
#endif

// DSpark mixes the same four target taps separately for each context
// projection. Only the fourth mix is needed by the next proposal block.
KERNEL(draft_mix) {
    SHARED float partial[8];
    GPU const bf *f = s.draft->fuse+4*s.di;
    float w = LANE<4 ? float(f[LANE]) : -INFINITY;
    w = exp(w-simd_max(w));
    w /= simd_sum(w);
    for (uint i=t; i<D; i+=256) {
        float v = 0;
        for (uint j=0; j<4; ++j) v += broadcast(w,j)*float(DR.taps[j*D+i]);
        DR.h[i] = bf(v);
    }
    float scale = rms(DR.h,t,partial);
    GPU bf *y = s.di==3 ? FEATURE(TOK.slot,TOK.pos) : DR.normalized;
    for (uint i=t; i<D; i+=256)
        y[i] = bf(float(DR.h[i])*scale*float(s.draft->mixNorm[s.di][i]));
}

KERNEL(draft_norm) {
    SHARED float partial[8];
    if (!s.op) {
        GPU const bf *x = s.embed+TOK.id*D;
        float scale = rms(x,t,partial);
        for (uint i=t; i<D; i+=256)
            DR.h[i] = rowID%8 && s.draft->mask ? s.draft->mask[i] : bf(float(x[i])*scale*float(s.embedNorm[i]));
        SYNC();
    }
    GPU const bf *w = s.op == ContextFC ? s.draft->hidden :
                      s.op == Selector ? s.draft->norm : DL.norm[s.mlp];
    float scale = rms(DR.h,t,partial);
    for (uint i=t; i<D; i+=256) {
        DR.normalized[i] = bf(float(DR.h[i])*scale*float(w[i]));
        if (s.op == Selector && (Tile==16 || !s.screen)) X.input[0][i] = DR.normalized[i];
    }
#if __CUDA_ARCH__ == 1200
    // Pack each eight-row draft once for all vocabulary tiles. The expert
    // workspace is free until the target starts verifying these proposals.
    if (s.op == Selector && s.screen) {
        SYNC();
        uint *packed = s.rows[rowID/8*8].bank.staged;
        for (uint i=t; i<D/4; i+=256) {
            const bf *v = DR.normalized+4*i;
            packed[i/4*32+rowID%8*4+i%4] = e4(float(v[0]),float(v[1])) |
                (uint(e4(float(v[2]),float(v[3])))<<16);
        }
    }
#endif
}

// The two-tap convolution resets at the start of every proposal block.
KERNEL(draft_conv) {
    uint i = groupX*128+t;
    if (s.feature) {
        DR.h[i] = bf(float(DR.h[i])+float(DR.out[i]));
        return;
    }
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
    GPU const bf *w = query ? l.qn : context && l.ctxNorm ? l.ctxNorm : l.kn;
    float sq = 0;
    for (uint i=t; i<128; i+=32) sq += float(x[i])*float(x[i]);
    float scale = rsqrt(simd_sum(sq)/128.f+1.e-6f);
    for (uint i=t; i<64; i+=32) {
        float theta = s.feature ? 19.93156857f : 13.28771238f;
        float phase = float(TOK.pos)*exp2(-float(i)*(theta/64.f));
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

// DSpark advances one state per proposal, beginning at the anchor.
// The feature belongs to the last committed target position.
KERNEL(recurrent) {
    uint start = rowID*8, i = start+s.di;
    GPU const Draft &d = *s.draft;
    GPU const Token &a = s.tokens[start];
    GPU const bf *prev = d.pred+s.tokens[i-1].id*256;
    GPU DraftRow &z = s.dr[i];
    float v[3];
    for (uint j=0; j<3; ++j) {
        uint k = j*256+COL;
        GPU const bf *w = d.recurrent+k*(512+2*D);
        v[j] = float(d.recurrentBias[k]) + product<256>(prev,w+256,LANE)
             + product<D>(z.normalized,w+512,LANE)
             + product<D>(FEATURE(a.slot,a.pos-1),w+512+D,LANE);
        if (s.di>1) v[j] += product<256>(s.dr[i-1].selector,w,LANE);
    }
    if (!LANE) {
        float gate = 1.f/(1.f+exp(-v[0]));
        float state = s.di>1 ? float(s.dr[i-1].selector[COL]) : 0.f;
        z.selector[COL] = bf(gate*state+(1.f-gate)*tanh(v[1]));
        z.conv[COL] = bf(tanh(v[2]));
    }
}

KERNEL(fold) {
    uint first = rowID*Tile, col = groupX*16;
    Product p = dense<D>(s.head+first*D,D,s.draft->shift+col*D,Tile,16,LANE);
    for (uint j=0; j<Results; j++)
        s.fold[(first+p.row(j,LANE))*FoldWidth+col+p.col(j,LANE)] = bf(p.v[j]);
}

// Add the recurrent correction before selecting candidates. Keep the
// best corrected logit from each 256-token vocabulary slice.
KERNEL(shift) {
    SHARED float scores[8];
    SHARED uint ids[8];
    uint row = rowID*8+s.di;
    GPU float *logits = s.logits+row*LogitStride;
    float peak = -INFINITY;
    uint id = Vocab;
    for (uint j=t/32; j<256; j+=8) {
        uint k = groupX*256+j;
        if (k>=Vocab) continue;
        GPU const bf *w = s.fold+k*FoldWidth;
        float score = logits[k]+float(w[256])+product<256>(s.dr[row].conv,w,LANE);
        if (score>peak) { peak = score; id = k; }
    }
    uint winner = min(bestIndex(peak,id,scores,ids,t),uint(Vocab-1));
    float high = simd_max(LANE<8 ? scores[LANE] : -INFINITY);
    if (!t) {
        s.rows[row].winners[groupX] = winner;
        logits[winner] = high;
    }
}

// The first prediction is always verified. Dropping a low-probability
// suffix saves expert reads without changing any accepted token.
FN uint proposal(uint id, uint i, float confidence) {
    return i==1 || confidence>=0.32f ? id : ~0u;
}

KERNEL(pick) {
    SHARED float scores[8];
    SHARED uint ids[8];
    uint start = rowID*8, row = start+s.di;
    GPU const float *logits = s.logits+row*LogitStride;
    float peak = -INFINITY;
    uint id = Vocab;
    for (uint j=t; j<Shards; j+=256) {
        uint k = s.rows[row].winners[j];
        if (logits[k]>peak) { peak=logits[k]; id=k; }
    }
    uint winner = min(bestIndex(peak,id,scores,ids,t),uint(Vocab-1));
    float weight = exp(30.f*(tanh(peak/30.f)-tanh(logits[winner]/30.f)));
    weight = simd_sum(weight);
    if (!LANE) scores[t/32] = weight;
    SYNC();
    float sum = simd_sum(LANE<8 ? scores[LANE] : 0.f);
    if (!t) {
        float conf = (s.di==1 ? 1.f : s.dr[start].scores[s.di-1])/sum;
        s.dr[start].scores[s.di] = conf;
        s.tokens[row].id = winner;
        s.result[start] = s.tokens[start].id;
        s.result[row] = proposal(winner,s.di,conf);
    }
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
        float w = LANE<16 ? exp(30.f*(tanh(logits[LANE]/30.f)-tanh(best/30.f))) : 0.f;
        confidence /= simd_sum(w);
        if (!t) {
            s.tokens[start+i].id = prev;
            s.result[start+i] = proposal(prev,i,confidence);
        }
        SYNC();
    }
}
