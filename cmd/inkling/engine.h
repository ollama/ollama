#include "weights.h"
#include "schedule.h"

// The only execution plan is the forward pass below. No model-provided code.
struct Runner {
    Device gpu;
    Scheduler scheduler;
    Weights weights{gpu, false, {}};
    string error;
    Step s{};
    Layer *layers;
    History *history[48], *temp;
    KV *cache[48];
    uint context, slots, window;
    int linearHistory = -1;
    Device::Kernel start, transfer, replicate, carry, prepare, compress, control, normalize, project,
        prologue, attend, bias, prefill, merge, output, residual, router, route, pack, up, activate,
        down, combine, head, maxima, argmax;
    Device::Kernel gather, matrix, sort, capture, linear, norm, conv, rope, gate, choose, mix, recurrent, shift, pick;

    void init(const char *src, bool gguf, uint ctx, uint parallel) {
        if (ctx > 1048576 || !parallel || parallel > InkSlots) throw runtime_error("invalid capacity");
        slots = parallel;
        scheduler.slots.resize(slots);
        gpu.init(src);
        start = gpu.compile("start");
        transfer = gpu.compile("transfer_history");
        replicate = gpu.compile("replicate");
        carry = gpu.compile("carry");
        prepare = gpu.compile("prepare");
        compress = gpu.compile("compress");
        control = gpu.compile("control");
        normalize = gpu.compile("normalize_input");
        project = gpu.compile("project");
#ifdef __APPLE__
        matrix = gpu.compile("prompt_linear");
#endif
        prologue = gpu.compile("prologue");
        attend = gpu.compile("attend");
        bias = gpu.compile("relative_bias");
        prefill = gpu.compile("prefill");
        merge = gpu.compile("merge_attention");
        output = gpu.compile("output_proj");
        residual = gpu.compile("residual");
        router = gpu.compile("router");
        route = gpu.compile("route");
        sort = gpu.compile("sort_routes");
#ifndef __APPLE__
        pack = gpu.compile("pack_input");
        if (gpu.grouped) gather = gpu.compile("gather");
#endif
        up = gpu.compile("expert_up");
        activate = gpu.compile("activate");
        down = gpu.compile("expert_down");
        combine = gpu.compile("combine");
        head = gpu.compile("head");
        maxima = gpu.compile("logit_max");
        argmax = gpu.compile("argmax");

        weights.gguf = gguf;
        layers = weights.bind(s);
        s.draft = weights.draft();
        scheduler.hasDraft = s.draft != nullptr;
        auto &d = weights.drafter;
        if (d.fuse) {
            mix = gpu.compile("draft_mix");
            recurrent = gpu.compile("recurrent");
            shift = gpu.compile("shift");
            pick = gpu.compile("pick");
            s.fold = (bf *)gpu.allocate(sizeof(bf)*LogitStride*FoldWidth,nullptr);
        }
        if (s.draft) {
            capture = gpu.compile("capture");
#ifdef __APPLE__
            linear = gpu.compile("draft_linear");
#endif
            norm = gpu.compile("draft_norm");
            conv = gpu.compile("draft_conv");
            rope = gpu.compile("draft_rope");
            gate = gpu.compile("draft_gate");
            if (!d.fuse) choose = gpu.compile("draft_choose");
        }
        // Prefer the requested context to a wide prompt chunk. Each slot
        // has eight full histories, forty sliding ones and 48 short filters.
        size_t available = gpu.remaining();
        uint batch = Batch;
        auto draftStride = [&](uint layer, uint n, uint keep) {
            if (!d.fuse) return std::min(n,2048+keep);
            return layer==1 ? n : std::min(n,1024+keep);
        };
        auto fits = [&](uint n) {
            uint outputs = std::min(batch, slots*InkCopy);
            size_t work = sizeof(Routes)+15*sizeof(Row)+Batch*(sizeof(Token)+2*sizeof(uint))
                        + batch*(sizeof(Row)+(s.draft ? sizeof(DraftRow) : 0))
                        + size_t(outputs)*LogitStride*sizeof(float);
            uint keep = batch+InkRewind;
            size_t kv = 8*pages(n) + 40*std::min(pages(n),1024+keep);
            for (uint i=0; i<d.count; ++i) kv += draftStride(i,n,keep);
            size_t history = 48*InkTail*sizeof(History);
            history += (sizeof(History)+(d.fuse ? D*sizeof(bf) : 0))*std::min(n,3+keep);
            return work+slots*(kv*sizeof(KV)+history) <= available;
        };
        while (batch>128 && !fits(ctx ? ctx : 1048576)) batch/=2;
        uint capacity = 0;
        for (uint bit=1048576; bit; bit/=2) {
            if (fits(capacity+bit)) capacity += bit;
            if (capacity == 1048576) break;
        }
        if (ctx > capacity || !capacity)
            throw runtime_error("insufficient GPU memory, up to "+to_string(capacity)+" tokens per slot");
        context = ctx ? ctx : capacity;
        scheduler.capacity = context;
        scheduler.batch = batch;
        uint keep = batch+InkRewind;
        s.promptStride = std::min(context,3+keep);
        temp = (History *)gpu.allocate(sizeof(History)*s.promptStride*slots, nullptr);
        window = std::min(pages(context),1024+keep);
        if (s.draft) s.dr = (DraftRow *)gpu.allocate(sizeof(DraftRow)*batch, nullptr);
        if (d.fuse) s.feature = (bf *)gpu.allocate(sizeof(bf)*D*s.promptStride*slots, nullptr);
        for (uint i=0; i<d.count; ++i) {
            s.draftStride[i] = draftStride(i,context,keep);
            s.draftCache[i] = (KV *)gpu.allocate(sizeof(KV)*s.draftStride[i]*slots, nullptr);
        }
        for (int i=0; i<48; ++i) {
            size_t stride = i%6 == 5 ? pages(context) : window;
            cache[i] = (KV *)gpu.allocate(sizeof(KV)*stride*slots, nullptr);
            history[i] = (History *)gpu.allocate(sizeof(History)*InkTail*slots, nullptr);
        }
        s.routes = (Routes *)gpu.allocate(sizeof(Routes), nullptr);
        s.rows = (Row *)gpu.allocate(sizeof(Row)*(batch+15), nullptr);
        uint outputs = std::min(batch, slots*InkCopy);
        s.logits = (float *)gpu.allocate(sizeof(float)*outputs*LogitStride, nullptr);
        gpu.allocateIO(s);
        if (d.fuse) {
            Token in{};
            int32_t out{};
            s.rowsN = 1;
            gpu.begin(s, &in);
            gpu.launch(gpu.compile("fold"),s,FoldWidth/16,32,LogitStride/Tile);
            gpu.finish(s, &out);
        }
    }

    static uint pages(uint n) { return (n+31)&~31u; }

    void run(Device::Kernel k, uint groups, uint threads = 128) {
        gpu.launch(k, s, groups, threads, s.rowsN);
    }

    void inputs(bool mlp, uint parts, int layer = 24) {
        s.mlp = mlp;
        run(prepare, s.loop ? 2*parts : parts, 256);
        if (s.loop) {
#ifndef __APPLE__
            if (s.rowsN>=4) {
                auto &x = *s.rows;
                for (uint j=0; j<parts; ++j) {
                    auto &a = weights.layers[layer].input[mlp ? 3 : j];
                    float *values = x.control[j];
                    gpu.multiply(a.down,x.pair[j],x.down[j],2*D,64,s.rowsN);
                    gpu.multiply(a.gain,x.down[j],values,64,2*D,s.rowsN,true);
                }
                run(control, parts, 256);
                return;
            }
#endif
            uint n = s.rowsN<16 ? s.rowsN : (s.rowsN+Tile-1)/Tile;
            uint cols = s.rowsN<16 ? 4 : 64;
            gpu.launch(compress, s, parts*64/cols, 128, n);
            gpu.launch(control, s, parts*D/cols, 128, n);
            run(normalize, parts, 256);
        }
    }

    void experts(Device::Kernel kernel, bool packed) {
        if (!s.grouped) return run(kernel, 8*D/4);
        uint pairs = s.rowsN*8;
        uint tiles = std::min(pairs, 128+(pairs-1)/(Tile*s.grouped));
#ifndef __APPLE__
        if (s.grouped>1 && packed) {
            s.op = kernel==up ? 0 : 1;
            gpu.launch(gather, s, 8, 128, tiles);
            s.op = 0;
        }
#endif
        gpu.launch(kernel, s, packed && s.grouped>1 ? D/128 : D/64, 128, tiles);
    }

    void draftLinear(const bf *x, const bf *w, bf *out, uint width, uint cols) {
#ifdef __APPLE__
        s.from = x;
        s.weights = w;
        s.dest = out;
        s.width = width;
        gpu.launch(linear, s, cols/64, 128, (s.rowsN+Tile-1)/Tile);
#else
        gpu.multiply(w,x,out,width,cols,s.rowsN,false,sizeof(DraftRow)/2);
#endif
    }

    void logits() {
#ifndef __APPLE__
        if (s.outputs >= 4) {
            gpu.multiply(s.head,s.rows[s.rowsN-s.outputs].input[0],s.logits,D,LogitStride,s.outputs,true);
        } else
#endif
        gpu.launch(head, s, s.outputs == 1 ? (Vocab+3)/4 : (Vocab+63)/64, 128, (s.outputs+Tile-1)/Tile);
        if (s.op==Selector && s.fold) return;
        gpu.launch(maxima, s, (Vocab+255)/256, 256, s.outputs);
        gpu.launch(argmax, s, 1, 256, s.outputs);
    }

    // Draft and verify in one submission. Both the proposals and the
    // target predictions come back in the same small result buffer.
    void propose(bool split) {
        Step target = s;
        s.tokens += s.rowsN-s.drafts;
        s.result += s.outputs;
        s.rowsN = s.outputs = s.drafts;
        s.op = 0;
        auto &x = *s.dr;
        auto &d = weights.drafter;
        uint width = d.heads*128;
        for (s.di=0; s.di<d.count; ++s.di) {
            auto &l = d.layers[s.di];
            for (s.mlp=0; s.mlp<2; ++s.mlp) {
                run(norm, 1, 256);
                auto input = x.normalized;
                if (l.taps[s.mlp]) {
                    s.op = Taps;
                    draftLinear(input,l.taps[s.mlp],x.dynamic,D,576);
                    run(conv, D/128);
                    input = x.conv;
                }
                if (!s.mlp) {
                    s.op = QKV;
                    draftLinear(input,l.q,x.q,D,width);
                    draftLinear(input,l.k,x.k,D,1024);
                    draftLinear(input,l.v,x.v,D,1024);
                    run(rope, d.heads+8, 32);
                    run(attend, d.heads*(split ? Splits : 1), 256);
                    if (split) run(merge, d.heads);
                    draftLinear(x.att,l.o,x.out,width,D);
                } else {
                    s.op = GateUp;
                    draftLinear(input,l.gate,x.gate,D,d.intermediate);
                    draftLinear(input,l.up,x.up,D,d.intermediate);
                    run(gate, d.intermediate/128);
                    draftLinear(x.gate,l.down,x.out,d.intermediate,D);
                }
                run(conv, D/128);
            }
        }
        s.op = Selector;
        run(norm, 1, 256);
        if (d.selector) draftLinear(x.normalized,d.selector,x.selector,D,256);
        logits();
        if (d.fuse) {
            for (s.di=1; s.di<8; ++s.di) {
                gpu.launch(recurrent, s, 256/4, 128, s.drafts/8);
                gpu.launch(shift, s, (Vocab+255)/256, 256, s.drafts/8);
                gpu.launch(pick, s, 1, 256, s.drafts/8);
            }
        } else gpu.launch(choose, s, 1, 512, s.drafts/8);
        s = target;
    }

    void multiply(const bf *w, const bf *x, bf *dest, uint width, uint cols, uint pitch=sizeof(Row)/2) {
#ifdef __APPLE__
        s.weights=w; s.from=x; s.dest=dest; s.width=width; s.columns=cols; s.pitch=pitch;
        gpu.launch(matrix,s,(cols+63)/64,128,(s.rowsN+63)/64);
#else
        gpu.multiply(w,x,dest,width,cols,s.rowsN,false,sizeof(Row)/2,pitch);
#endif
    }

    // Large projections use cuBLAS or Metal matrix tiles. The small
    // kernels can write straight into discontiguous slot histories.
    void denseLayer(int layer, bool out) {
        uint n = s.rowsN, cols = n == 1 ? 4 : 64;
        bool global = layer%6 == 5;
        if (n >= Gemm) {
            auto &w = weights.layers[layer];
            Row &x = *s.rows;
            auto ring = linearHistory<0 ? nullptr : s.history+linearHistory;
            uint pitch = ring ? sizeof(History)/2 : sizeof(Row)/2;
            if (out) multiply(w.out,x.attended,ring ? ring->residual[0] : x.output[0],3072,D,pitch);
            else {
                bf *dst[] = {x.q,x.rel,x.gate,x.sink,x.output[0],x.output[1],x.dyn[0],x.dyn[1]};
                int widths[] = {3072,384,3072,24,1024,1024,32,32};
                if (ring) { dst[4] = ring->kv[0]; dst[5] = ring->kv[1]; }
                int first = 0;
#ifndef __APPLE__
                multiply(w.proj[0],x.input[0],x.q,D,6656);
                first = 4;
#endif
                for (int j=first; j<(global ? 8 : 6); ++j) {
                    int part = j<4 || !(global || s.loop) ? 0 : 1+j%2;
                    multiply(w.proj[j],x.input[part],dst[j],D,widths[j],j==4 || j==5 ? pitch : sizeof(Row)/2);
                }
            }
            if (!ring) run(out ? output : project, out ? D/128 : 2048/128);
            return;
        }
        uint columns = out ? D : 8608+64*global;
        uint rows = Tile;
        gpu.launch(out ? output : project, s, (columns+cols-1)/cols, 128, (n+rows-1)/rows);
    }

    void step(Token *in, int n, int outputs, int drafts, int32_t *out) {
        if (n < 1 || n > scheduler.batch || outputs < 0 || outputs > n) throw runtime_error("invalid batch");
        bool split = false;
        int tiles = 0;
        for (int i = 0; i < n; i++) {
            // Stop each attention tile at a slot or position boundary.
            if (!i || in[tiles-1].count == QueryRows || in[i].slot != in[i-1].slot || in[i].pos != in[i-1].pos+1) {
                in[tiles].first = i;
                in[tiles++].count = 0;
            }
            ++in[tiles-1].count;
            split |= n < 64 && in[i].pos >= SplitAt;
            if (in[i].id >= Vocab || in[i].pos >= context || in[i].slot >= slots)
                throw runtime_error("invalid token, position or slot");
        }
        bool tiled = n >= tiles*4 && (n >= 64 || (n > outputs && n >= 16 && in[0].pos >= 256));

        // Long prompts share one workspace across the 48 layer visits.
        // Decode writes directly into the per-layer history.
        int spans = n>InkCopy ? historyRows(in,n) : 0;
        s.tail = spans ? s.promptStride : InkTail;

        // Consecutive positions can write the convolution ring directly.
        uint base = in[0].pos%s.tail;
        bool contiguous = std::all_of(in, in+n, [&](Token x) { return x.slot == in[0].slot; });
        uint rows = Tile==8 ? n : (n+63)&~63u; // Metal writes whole tiles, including padding.
        linearHistory = contiguous && base+rows <= s.tail ? int(in[0].slot*s.tail+base) : -1;
        s.rowsN = n;
        s.outputs = outputs;
        s.drafts = drafts;
        s.slices = 0;
        s.op = 0;
        s.followers[0] = uint(scheduler.followers);
        s.followers[1] = uint(scheduler.followers>>32);
        gpu.begin(s, in);
        if (drafts) propose(split);
#ifdef __APPLE__
        if (drafts) gpu.flush();
#endif
        run(start, 1, 256);
        s.blocks = 1;
        // Prelude 0..5, three passes through 6..17, then 18..23.
        for (int v = 0; v < 48; v++) {
            int i = v < 18 ? v : v < 42 ? 6+(v-6)%12 : v-24;
            bool global = i%6 == 5;
            s.layer = layers+i;
            s.saved = history[v];
            s.history = spans ? temp : s.saved;
            if (spans && (in[0].pos || !contiguous)) gpu.launch(transfer,s,3,256,spans);
            s.cache = cache[v];
            s.stride = global ? pages(context) : window;
            s.loop = v >= 18 && v < 42;
            if (s.loop && i == 6) {
                run(carry, D/128);
                s.blocks = 2;
            }
            if (s.draft && (v == 5 || v == 23 || v == 41)) {
                s.di = (v-5)/18;
                run(capture, 1);
            }
            inputs(false, global || s.loop ? 3 : 1, i);
            denseLayer(i, false);
            run(prologue, 24, 32);
            // One verification block shares the keys across its eight
            // queries. Split the key range to keep the GPU occupied.
            if (drafts==8 && n==8 && (Tile==8 || in[0].pos>=SplitAt))
                s.slices = std::min(32u,(in[0].pos+8+31)/32);
            if (tiled || s.slices) {
#ifdef __APPLE__
                run(bias, 48);
                uint groups = 24, threads = 32;
#else
                if (s.slices) run(bias, 48);
                else gpu.relative(weights.layers[i].relative,s.rows,n);
                uint groups = 8, threads = s.slices ? 96 : 192;
#endif
                gpu.launch(prefill, s, groups*std::max(1u,s.slices), threads, tiles);
                if (s.slices) run(merge, 24);
                s.slices = 0;
            } else {
                run(attend, split ? 24*Splits : 24, 256);
                if (split) run(merge, 24);
            }
            denseLayer(i, true);
            s.boundary = i%6 == 0;
            if (s.boundary) s.blocks++;
            run(residual, D/128);
            inputs(true, 1, i);
            bool packed = weights.layers[i].up.format <= MX;
            s.grouped = packed ? gpu.grouped : n >= 4;
            if (s.grouped && n>=256) s.grouped = ExpertRows/Tile;
#ifndef __APPLE__
            if (n>=128) gpu.multiply(weights.layers[i].router,s.rows->input[0],s.rows->scores,D,128,n,true);
#else
            if (n>=16) gpu.launch(router,s,2,128,(n+15)/16);
#endif
            else run(router, 128/4);
            run(route, 1, 32);
            if (s.grouped>1) gpu.launch(sort,s,1,128,1);
#ifndef __APPLE__
            if (packed) run(pack, 1, 256);
#endif
            experts(up, packed);
#ifndef __APPLE__
            if (!packed || !s.grouped) run(activate, 8*1152/128);
            if (packed) run(pack, 8, 256);
#else
            if (!s.grouped) run(activate, 8*1152/128);
#endif
            experts(down, packed);
            run(combine, D/128);
            run(residual, D/128);
            if (spans) gpu.launch(transfer,s,InkTail,256,spans);
            if (scheduler.followers) run(replicate, slots, 256);
        }
        if (outputs || s.draft) {
            // A single prompt can outgrow the draft's sliding window.
            // Keep the suffix reachable after a rewind, plus any logits.
            Step full = s;
            auto &d = weights.drafter;
            if (!drafts && contiguous && !d.fuse) {
                uint keep = s.draft ? 2048+InkRewind : 0;
                uint skip = s.rowsN-std::min(s.rowsN, std::max(keep,s.outputs));
                s.tokens += skip;
                s.rows += skip;
                if (s.draft) s.dr += skip;
                s.rowsN -= skip;
            }
            s.layer = layers+24;
            s.loop = 0;
            inputs(false, 1);
            if (outputs) logits();
            if (s.draft) {
                s.di = 3;
                run(capture, 1);
                auto &x = *s.dr;
                if (d.fc) {
                    s.op = ContextFC;
                    draftLinear(x.taps,d.fc,x.h,4*D,D);
                    run(norm, 1, 256);
                }
                s.op = ContextKV;
                for (s.di=0; s.di<d.count; ++s.di) {
                    auto &l = d.layers[s.di];
                    if (d.fuse) run(mix, 1, 256);
                    draftLinear(x.normalized,d.fuse ? l.ctxK : l.k,x.ctx[s.di][0],D,1024);
                    draftLinear(x.normalized,d.fuse ? l.ctxV : l.v,x.ctx[s.di][1],D,1024);
                }
                if (d.fuse) run(mix, 1, 256); // Last mix conditions the recurrent head.
                run(rope, 8*d.count, 32);
                if (scheduler.followers) run(replicate, slots, 256);
            }
            s = full;
        }
        gpu.finish(s, out);
        for (int i = 0; i < outputs; ++i)
            if (out[i] < 0 || out[i] >= Vocab) throw runtime_error("invalid model output");
    }
};

template<typename F>
const char *checked(Runner *r, F f) {
    try {
#ifdef __OBJC__
        @autoreleasepool { f(); }
#else
        f();
#endif
        return nullptr;
    } catch (const std::exception &e) {
        r->error = e.what();
        return r->error.c_str();
    }
}

Runner *create() { return new Runner{}; }
void destroy(Runner *r) { delete r; }
const char *tensor(Runner *r, const char *name, const char *type, const char *path, int64_t offset, int64_t bytes) {
    return checked(r, [&] {
        if (!r->weights.files.emplace(name, Tensor{type, path, offset, bytes}).second)
            throw runtime_error(string("duplicate tensor ")+name);
    });
}
const char *load(Runner *r, const char *src, int gguf, int ctx, int slots) {
    return checked(r, [&] { r->init(src, gguf, ctx, slots); });
}
int capacity(Runner *r) { return r->context; }
const char *submit(Runner *r, uint64_t request, const int32_t *ids, int n, int limit, int stop, int *wait_us) {
    return checked(r, [&] {
        if (n < 1 || limit < 1 || int64_t(n)+limit > r->context) throw runtime_error("invalid request length");
        *wait_us = r->scheduler.submit(request, ids, n, limit, stop);
    });
}
void cancel_request(Runner *r, uint64_t request) { r->scheduler.cancel(request); }
const char *advance(Runner *r, Completion *out, int *count) {
    return checked(r, [&] {
        try {
            *count = r->scheduler.advance(out, [&](Token *in, int n, int h, int drafts, int32_t *ids) {
                r->step(in, n, h, drafts, ids);
            });
        } catch (...) {
            // A partial GPU step invalidates every attached cache.
            for (auto &slot : r->scheduler.slots) slot = Slot{};
            throw;
        }
    });
}
