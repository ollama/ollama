#pragma once
#include "runner.h"
#include <algorithm>
#include <cstdint>
#include <vector>

// Each slot owns one sequence's KV and convolution rings. Only [0,cached)
// has been evaluated. A generated token becomes an input on the next step.
struct Slot {
    std::vector<int32_t> ids;
    int cached = 0, floor = 0, prompt = 0, remaining = 0;

    int prefix(const int32_t *tokens, int n) const {
        int i = 0;
        // Re-evaluate the last prompt token to get its logits.
        while (i < cached && i+1 < n && ids[i] == tokens[i]) ++i;
        return i >= floor ? i : 0;
    }

    void commit(int n) {
        cached = n;
        floor = std::max(floor, n-InkRewind);
    }

    // For edits, try copying from an earlier occurrence in this request.
    int propose(Token *dst, int slot, int limit) const {
        const int end = ids.size();
        for (int j = end-5; j >= std::max(0, end-8192); --j) {
            if (!std::equal(ids.end()-4, ids.end(), ids.begin()+j)) continue;
            int count = std::min(limit, end-j-4);
            for (int k = 0; k < count; ++k)
                dst[k] = {unsigned(ids[j+4+k]), unsigned(end+k), unsigned(slot)};
            return count;
        }
        return 0;
    }
};

struct Scheduler {
    std::vector<Slot> slots;
    Token rows[InkBatch], heads[InkBatch];
    int32_t predictions[InkBatch];

    int submit(const int32_t *ids, int n, int limit, int &reused) {
        int best = -1;
        reused = -1;
        for (int i = 0; i < int(slots.size()); ++i) {
            auto &s = slots[i];
            if (s.remaining) continue;
            int k = s.prefix(ids, n);
            if (k > reused || (k == reused && s.cached < slots[best].cached)) {
                best = i;
                reused = k;
            }
        }
        if (best < 0) return -1;
        auto &s = slots[best];
        s.ids.assign(ids, ids+n);
        s.remaining = limit;
        s.prompt = n;
        s.cached = reused;
        if (!reused) s.floor = 0;
        return best;
    }

    template<class Forward>
    int advance(uint64_t cancelled, Completion *out, Forward forward) {
        int active = 0;
        for (unsigned i = 0; i < slots.size(); ++i) {
            if (cancelled & (uint64_t(1)<<i)) slots[i].remaining = 0;
            active += slots[i].remaining != 0;
        }
        if (!active) return 0;

        // Keep all rows requiring the vocabulary projection at the end.
        int n = 0, h = 0, budget = InkBatch/active;
        for (unsigned i = 0; i < slots.size(); ++i) {
            auto &s = slots[i];
            if (!s.remaining) continue;
            int end = std::min(int(s.ids.size()), s.cached+budget);
            for (int j = s.cached; j < end; ++j) {
                Token input{unsigned(s.ids[j]), unsigned(j), i};
                if (j+1 < int(s.ids.size())) rows[n++] = input;
                else {
                    heads[h++] = input;
                    if (end > s.prompt)
                        h += s.propose(heads+h, i, std::min({15, budget-1, s.remaining-1}));
                }
            }
            s.commit(end);
        }
        std::copy_n(heads, h, rows+n);
        forward(rows, n+h, h, predictions);

        int count = 0;
        for (int j = 0; j < h; ++j) {
            auto &x = rows[n+j];
            auto &s = slots[x.slot];
            // One mismatch invalidates this slot's entire speculative suffix.
            if (!s.remaining || x.pos+1 != s.ids.size() || x.id != unsigned(s.ids.back())) continue;
            s.commit(s.ids.size());
            int id = predictions[j];
            --s.remaining;
            if (id == 200006) s.remaining = 0;
            out[count++] = {int(x.slot), id, id == 200006 ? InkStop : s.remaining ? InkMore : InkLength};
            if (s.remaining) s.ids.push_back(id);
        }
        return count;
    }
};
