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
    Device::Kernel start, carry, prepare, compress, control, normalize, project,
        prologue, attend, merge, output, residual, router, route, pack, up, activate,
        down, combine, head, argmax;

    void init(const char *src, bool gguf, uint ctx, uint parallel) {
        if (ctx > 1048576 || !parallel || parallel > InkSlots) throw runtime_error("invalid capacity");
        slots = parallel;
        scheduler.slots.resize(slots);
        gpu.init(src);
        start = gpu.compile("start");
        carry = gpu.compile("carry");
        prepare = gpu.compile("prepare");
        compress = gpu.compile("compress");
        control = gpu.compile("control");
        normalize = gpu.compile("normalize_input");
        project = gpu.compile("project");
        prologue = gpu.compile("prologue");
        attend = gpu.compile("attend");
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
        argmax = gpu.compile("argmax");

        weights.gguf = gguf;
        layers = weights.bind(s);
        // Each slot has forty sliding windows, forty-eight convolution
        // rings and eight global KV arrays. Only the last grow with context.
        size_t fixed = 40*sizeof(KV)*Window + 48*sizeof(History)*Tail;
        size_t scratch = Batch*(sizeof(Row) + sizeof(float)*Vocab + sizeof(Token) + sizeof(uint));
        size_t available = gpu.remaining();
        size_t reserved = scratch + fixed*slots;
        size_t capacity = available > reserved ? (available-reserved)/(8*sizeof(KV)*slots) : 0;
        if (capacity > 1048576) capacity = 1048576;
        if (ctx > capacity || !capacity)
            throw runtime_error("insufficient GPU memory, up to "+to_string(capacity)+" tokens per slot");
        context = ctx ? ctx : capacity;
        for (int i = 0; i < 48; i++) {
            size_t stride = i%6 == 5 ? context : Window;
            cache[i] = (KV *)gpu.allocate(sizeof(KV)*stride*slots, nullptr);
            history[i] = (History *)gpu.allocate(sizeof(History)*Tail*slots, nullptr);
        }
        s.rows = (Row *)gpu.allocate(sizeof(Row)*Batch, nullptr);
        s.logits = (float *)gpu.allocate(sizeof(float)*Batch*Vocab, nullptr);
        gpu.allocateIO(s);
    }

    void run(Device::Kernel k, uint groups, uint threads = 128) {
        gpu.launch(k, s, groups, threads, s.rowsN);
    }

    void inputs(bool mlp, uint parts) {
        s.mlp = mlp;
        run(prepare, s.loop ? 2*parts : parts, 256);
        if (s.loop) {
            run(compress, parts*64/4);
            run(control, parts*D/4);
            run(normalize, parts, 256);
        }
    }

    void step(const Token *in, int n, int outputs, int32_t *out) {
        if (n < 1 || n > Batch || outputs < 0 || outputs > n) throw runtime_error("invalid batch");
        bool split = false;
        for (int i = 0; i < n; i++) {
            split |= in[i].pos >= 256;
            if (in[i].id >= Vocab || in[i].pos >= context || in[i].slot >= slots)
                throw runtime_error("invalid token, position or slot");
        }
        s.rowsN = n;
        s.outputs = outputs;
        gpu.begin(s, in);
        run(start, 1, 32);
        s.blocks = 1;
        // Prelude 0..5, three passes through 6..17, then 18..23.
        for (int v = 0; v < 48; v++) {
            int i = v < 18 ? v : v < 42 ? 6+(v-6)%12 : v-24;
            bool global = i%6 == 5;
            s.layer = layers+i;
            s.history = history[v];
            s.cache = cache[v];
            s.stride = global ? context : Window;
            s.loop = v >= 18 && v < 42;
            if (s.loop && i == 6) {
                run(carry, D/128);
                s.blocks = 2;
            }
            inputs(false, global || s.loop ? 3 : 1);
            gpu.launch(project, s, (8600 + (global ? 64 : 0))/4, 128, (n+Tile-1)/Tile);
            run(prologue, 24, 32);
            run(attend, split ? 24*16 : 24, 256);
            if (split) run(merge, 24);
            gpu.launch(output, s, D/4, 128, (n+Tile-1)/Tile);
            s.boundary = i%6 == 0;
            if (s.boundary) s.blocks++;
            run(residual, D/128);
            inputs(true, 1);
            run(router, 128/4);
            run(route, 1, 32);
            if (!weights.gguf) run(pack, 1, 256);
            run(up, 8*D/4);
            run(activate, 8*1152/128);
            if (!weights.gguf) run(pack, 8, 256);
            run(down, 8*D/4);
            run(combine, D/128);
            run(residual, D/128);
        }
        if (outputs) {
            s.layer = layers+24;
            s.loop = 0;
            inputs(false, 1);
            gpu.launch(head, s, (Vocab+3)/4, 128, (outputs+Tile-1)/Tile);
            gpu.launch(argmax, s, 1, 256, outputs);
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
const char *submit(Runner *r, const int32_t *ids, int n, int limit, int *slot, int *reused) {
    return checked(r, [&] {
        if (n < 1 || limit < 1 || int64_t(n)+limit > r->context) throw runtime_error("invalid request length");
        *slot = r->scheduler.submit(ids, n, limit, *reused);
        if (*slot < 0) throw runtime_error("no free slot");
    });
}
const char *advance(Runner *r, uint64_t cancelled, Completion *out, int *count) {
    return checked(r, [&] {
        try {
            *count = r->scheduler.advance(cancelled, out, [&](Token *in, int n, int h, int32_t *ids) {
                r->step(in, n, h, ids);
            });
        } catch (...) {
            // A partial GPU step invalidates every attached cache.
            for (auto &slot : r->scheduler.slots) slot = Slot{};
            throw;
        }
    });
}
