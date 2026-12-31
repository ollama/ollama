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
    History *history[48];
    KV *cache[48];
    uint context, slots;
    Device::Kernel start, replicate, carry, prepare, compress, control, normalize, project,
        prologue, attend, bias, prefill, merge, output, residual, router, route, pack, up, activate,
        down, combine, head, maxima, argmax;
    Device::Kernel capture, linear, norm, conv, rope, gate, choose;

    void init(const char *src, bool gguf, uint ctx, uint parallel) {
        if (ctx > 1048576 || !parallel || parallel > InkSlots) throw runtime_error("invalid capacity");
        slots = parallel;
        scheduler.slots.resize(slots);
        gpu.init(src);
        start = gpu.compile("start");
        replicate = gpu.compile("replicate");
        carry = gpu.compile("carry");
        prepare = gpu.compile("prepare");
        compress = gpu.compile("compress");
        control = gpu.compile("control");
        normalize = gpu.compile("normalize_input");
        project = gpu.compile("project");
        prologue = gpu.compile("prologue");
        attend = gpu.compile("attend");
        bias = gpu.compile("relative_bias");
        prefill = gpu.compile("prefill");
        merge = gpu.compile("merge_attention");
        output = gpu.compile("output_proj");
        residual = gpu.compile("residual");
        router = gpu.compile("router");
        route = gpu.compile("route");
        pack = gpu.compile("pack_input");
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
        scheduler.dflash = s.draft != nullptr;
        if (s.draft) {
            capture = gpu.compile("capture");
#ifdef __APPLE__
            linear = gpu.compile("draft_linear");
#endif
            norm = gpu.compile("draft_norm");
            conv = gpu.compile("draft_conv");
            rope = gpu.compile("draft_rope");
            gate = gpu.compile("draft_gate");
            choose = gpu.compile("draft_choose");
            s.dr = (DraftRow *)gpu.allocate(sizeof(DraftRow)*Batch, nullptr);
        }
        // A slot has 8 global visits, 40 sliding visits and 48 short
        // convolutions. A ring never needs more than one full context.
        uint outputs = std::min(uint(Batch), slots*InkCopy);
        size_t scratch = sizeof(Routes)+Batch*(sizeof(Row)+sizeof(Token)+2*sizeof(uint))
                       + size_t(outputs)*Vocab*sizeof(float);
        size_t available = gpu.remaining();
        size_t budget = available > scratch ? (available-scratch)/slots : 0;
        auto fits = [&](uint n) {
            size_t kv = 8*n + 40*std::min(n,uint(Window));
            if (s.draft) kv += 5*std::min(n,uint(DraftWindow));
            return kv*sizeof(KV)+48*sizeof(History)*std::min(n,uint(Tail)) <= budget;
        };
        uint capacity = 0;
        for (uint bit=1048576; bit; bit/=2) {
            if (fits(capacity+bit)) capacity += bit;
            if (capacity == 1048576) break;
        }
        if (ctx > capacity || !capacity)
            throw runtime_error("insufficient GPU memory, up to "+to_string(capacity)+" tokens per slot");
        context = ctx ? ctx : capacity;
        s.tail = std::min(context,uint(Tail));
        s.draftStride = std::min(context,uint(DraftWindow));
        if (s.draft) s.draftCache = (KV *)gpu.allocate(sizeof(KV)*5*s.draftStride*slots, nullptr);
        for (int i=0; i<48; ++i) {
            size_t stride = i%6 == 5 ? context : std::min(context,uint(Window));
            cache[i] = (KV *)gpu.allocate(sizeof(KV)*stride*slots, nullptr);
            history[i] = (History *)gpu.allocate(sizeof(History)*s.tail*slots, nullptr);
        }
        s.routes = (Routes *)gpu.allocate(sizeof(Routes), nullptr);
        s.rows = (Row *)gpu.allocate(sizeof(Row)*Batch, nullptr);
        s.logits = (float *)gpu.allocate(sizeof(float)*outputs*Vocab, nullptr);
        gpu.allocateIO(s);
    }

    void run(Device::Kernel k, uint groups, uint threads = 128) {
        gpu.launch(k, s, groups, threads, s.rowsN);
    }

    void inputs(bool mlp, uint parts) {
        s.mlp = mlp;
        run(prepare, s.loop ? 2*parts : parts, 256);
        if (s.loop) {
            uint n = s.rowsN<16 ? s.rowsN : (s.rowsN+Tile-1)/Tile;
            uint cols = s.rowsN<16 ? 4 : 64;
            gpu.launch(compress, s, parts*64/cols, 128, n);
            gpu.launch(control, s, parts*D/cols, 128, n);
            run(normalize, parts, 256);
        }
    }

    void experts(Device::Kernel kernel) {
        if (!s.grouped) return run(kernel, 8*D/4);
        uint pairs = s.rowsN*8;
        gpu.launch(kernel, s, std::min(pairs, 128+(pairs-1)/(Tile*s.grouped)), 128, D/64);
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
            gpu.multiply(s.head,s.rows[s.rowsN-s.outputs].input[0],s.logits,D,Vocab,s.outputs,true);
        } else
#endif
        gpu.launch(head, s, s.outputs == 1 ? (Vocab+3)/4 : (Vocab+63)/64, 128, (s.outputs+Tile-1)/Tile);
        gpu.launch(maxima, s, (Vocab+255)/256, 256, s.outputs);
        gpu.launch(argmax, s, 1, 256, s.outputs);
    }

    // Draft and verify in one submission. Both the proposals and the
    // target predictions come back in the same small result buffer.
    void propose() {
        Step target = s;
        s.tokens += s.rowsN-s.drafts;
        s.result += s.outputs;
        s.rowsN = s.outputs = s.drafts;
        s.op = 0;
        auto &x = *s.dr;
        for (s.di=0; s.di<5; ++s.di) {
            auto &l = weights.drafter.layers[s.di];
            for (s.mlp=0; s.mlp<2; ++s.mlp) {
                run(norm, 1, 32);
                s.op = Taps;
                draftLinear(x.normalized,l.taps[s.mlp],x.dynamic,D,576);
                run(conv, D/128);
                if (!s.mlp) {
                    s.op = QKV;
                    draftLinear(x.conv,l.q,x.q,D,4096);
                    draftLinear(x.conv,l.k,x.k,D,1024);
                    draftLinear(x.conv,l.v,x.v,D,1024);
                    run(rope, 40, 32);
                    run(attend, 32, 256);
                    draftLinear(x.att,l.o,x.out,4096,D);
                } else {
                    s.op = GateUp;
                    draftLinear(x.conv,l.gate,x.gate,D,6912);
                    draftLinear(x.conv,l.up,x.up,D,6912);
                    run(gate, 6912/128);
                    draftLinear(x.gate,l.down,x.out,6912,D);
                }
                run(conv, D/128);
            }
        }
        s.op = Selector;
        run(norm, 1, 32);
        draftLinear(x.normalized,weights.drafter.selector,x.selector,D,256);
        logits();
        gpu.launch(choose, s, 1, 512, s.drafts/8);
        s = target;
    }

    // Large CUDA products use cuBLAS. Keep the small projection kernels
    // for single tokens, including the vocabulary projection.
    void denseLayer(int layer, bool out) {
        uint n = s.rowsN, cols = n == 1 ? 4 : 64;
        bool global = layer%6 == 5;
#ifndef __APPLE__
        if (n >= 4) {
            auto &w = weights.layers[layer];
            Row &x = *s.rows;
            if (out) gpu.multiply(w.out,x.attended,x.output[0],3072,D,n);
            else {
                bf *dst[] = {x.q,x.rel,x.gate,x.sink,x.output[0],x.output[1],x.dyn[0],x.dyn[1]};
                int widths[] = {3072,384,3072,24,1024,1024,32,32};
                for (int j=0; j<(global ? 8 : 6); ++j) {
                    int part = j<4 || !(global || s.loop) ? 0 : 1+j%2;
                    gpu.multiply(w.proj[j],x.input[part],dst[j],D,widths[j],n);
                }
            }
            run(out ? output : project, out ? D/128 : 2048/128);
            return;
        }
#endif
        uint columns = out ? D : 8608+64*global;
        gpu.launch(out ? output : project, s, (columns+cols-1)/cols, 128, (n+Tile-1)/Tile);
    }

    void step(Token *in, int n, int outputs, int drafts, int32_t *out) {
        if (n < 1 || n > Batch || outputs < 0 || outputs > n) throw runtime_error("invalid batch");
        bool split = false;
        int tiles = 0;
        for (int i = 0; i < n; i++) {
            // Stop each attention tile at a slot or position boundary.
            if (!i || in[tiles-1].count == 16 || in[i].slot != in[i-1].slot || in[i].pos != in[i-1].pos+1) {
                in[tiles].first = i;
                in[tiles++].count = 0;
            }
            ++in[tiles-1].count;
            split |= n < 32 && in[i].pos >= 256;
            if (in[i].id >= Vocab || in[i].pos >= context || in[i].slot >= slots)
                throw runtime_error("invalid token, position or slot");
        }
        bool tiled = n >= tiles*4 && (n >= 64 || (n > outputs && n >= 16 && in[0].pos >= 256));

        s.rowsN = n;
        s.outputs = outputs;
        s.drafts = drafts;
        s.op = 0;
        s.followers[0] = uint(scheduler.followers);
        s.followers[1] = uint(scheduler.followers>>32);
        gpu.begin(s, in);
        if (drafts) propose();
        run(start, 1, 32);
        s.blocks = 1;
        // Prelude 0..5, three passes through 6..17, then 18..23.
        for (int v = 0; v < 48; v++) {
            int i = v < 18 ? v : v < 42 ? 6+(v-6)%12 : v-24;
            bool global = i%6 == 5;
            s.layer = layers+i;
            s.history = history[v];
            s.cache = cache[v];
            s.stride = global ? context : std::min(context,uint(Window));
            s.loop = v >= 18 && v < 42;
            if (s.loop && i == 6) {
                run(carry, D/128);
                s.blocks = 2;
            }
            if (s.draft && (v == 5 || v == 23 || v == 41)) {
                s.di = (v-5)/18;
                run(capture, 1);
            }
            inputs(false, global || s.loop ? 3 : 1);
            denseLayer(i, false);
            run(prologue, 24, 32);
            if (tiled) {
                run(bias, 48);
                gpu.launch(prefill, s, 24, 32, tiles);
            } else {
                run(attend, split ? 24*16 : 24, 256);
                if (split) run(merge, 24);
            }
            denseLayer(i, true);
            s.boundary = i%6 == 0;
            if (s.boundary) s.blocks++;
            run(residual, D/128);
            inputs(true, 1);
            bool packed = weights.layers[i].up.format <= MX;
            s.grouped = packed ? gpu.grouped && (Tile == 8 || n >= 4) : n >= 4;
            if (s.grouped && n>=256) s.grouped = 32/Tile;
            run(router, 128/4);
            run(route, 1, 32);
            if (packed) run(pack, 1, 256);
            experts(up);
            run(activate, 8*1152/128);
            if (packed) run(pack, 8, 256);
            experts(down);
            run(combine, D/128);
            run(residual, D/128);
            if (scheduler.followers) run(replicate, slots, 256);
        }
        if (outputs || s.draft) {
            s.layer = layers+24;
            s.loop = 0;
            inputs(false, 1);
            if (outputs) logits();
            if (s.draft) {
                s.di = 3;
                run(capture, 1);
                auto &x = *s.dr;
                s.op = ContextFC;
                draftLinear(x.taps,weights.drafter.fc,x.h,4*D,D);
                run(norm, 1, 32);
                s.op = ContextKV;
                for (int j=0; j<5; ++j) {
                    auto &l = weights.drafter.layers[j];
                    draftLinear(x.normalized,l.k,x.ctx[j][0],D,1024);
                    draftLinear(x.normalized,l.v,x.ctx[j][1],D,1024);
                }
                run(rope, 40, 32);
                if (scheduler.followers) run(replicate, slots, 256);
            }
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
const char *submit(Runner *r, uint64_t request, const int32_t *ids, int n, int limit, int *wait_us) {
    return checked(r, [&] {
        if (n < 1 || limit < 1 || int64_t(n)+limit > r->context) throw runtime_error("invalid request length");
        *wait_us = r->scheduler.submit(request, ids, n, limit);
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
