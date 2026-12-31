#pragma once
#include "runner.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Slots share KV pages and own their convolution rings. Only [0,cached)
// has been evaluated. A generated token becomes an input on the next step.
struct Slot {
    using Clock = std::chrono::steady_clock;
    uint64_t request = 0;
    Clock::time_point start, first;
    int reused = 0, generated = 0, stop = -1;
    int32_t before = -1, after = -1;
    int copyOffset = 0;
    std::vector<int32_t> ids;
    int cached = 0, floor = 0, prompt = 0, remaining = 0;

    int prefix(const int32_t *tokens, int n) const {
        int i = 0;
        // Re-evaluate the last prompt token to get its logits.
        while (i < cached && i+1 < n && ids[i] == tokens[i]) ++i;
        // Common chat framing alone should not displace a reusable prompt.
        // Keep short exact repeats and extensions of an existing sequence.
        if (i < 64 && i < cached && i+1 < n) return 0;
        return i >= floor ? i : 0;
    }

    void commit(int n, int proposed = 0) {
        cached = n;
        // Rejected proposals still overwrote rows in the history ring.
        floor = std::max(floor, n+proposed-InkRewind);
    }

    // For edits, try copying from an earlier occurrence in this request.
    int propose(Token *dst, int slot, int limit, bool promptOnly) {
        const int end = ids.size();
        int stop = promptOnly ? prompt : end;
        if (end < 5) return 0;
        // After a substitution, stay aligned with the same source
        // when the three preceding tokens still match.
        int src = end-copyOffset;
        if (src < 4 || src >= stop || !std::equal(ids.end()-4,ids.end()-1,ids.begin()+src-4)) {
            // Only displace the neural draft for a substantial match.
            int match = promptOnly ? 16 : 4;
            int first = std::max(match,end-8192);
            src = std::min(end-1, stop-1);
            while (src >= first && !std::equal(ids.end()-match,ids.end(),ids.begin()+src-match)) --src;
            if (src < first || (promptOnly && stop-src<match)) return 0;
        }
        copyOffset = end-src;
        int count = std::min(limit, stop-src);
        for (int k=0; k<count; ++k) {
            int id = ids[src+k];
            dst[k] = {unsigned(id == before ? after : id), unsigned(end+k), unsigned(slot)};
        }
        return count;
    }
};

// The final prompt rows may be separated from their slots by other prompts.
inline int historyRows(Token *in, int n) {
    int slots[InkSlots] = {}, count = 0;
    for (int i=0; i<n; ++i) {
        int &index = slots[in[i].slot];
        if (!index) {
            in[count].slotFirst = i;
            in[count].slotCount = 0;
            index = ++count;
        }
        ++in[index-1].slotCount;
    }
    return count;
}

struct Scheduler {
    std::vector<Slot> slots;
    Token rows[InkBatch], heads[InkBatch];
    int32_t predictions[2*InkBatch];
    int capacity = 0, batch = InkBatch;
    bool hasDraft = false;
    uint64_t followers = 0;
    int source = -1, target = -1;

    // Prefill one common span even when other clients have unrelated
    // prompts. Each follower keeps its own final token for sampling.
    int sharedPrompt() {
        for (unsigned src=0; src<slots.size(); ++src) {
            auto &lead = slots[src];
            int begin = lead.cached, end = std::min(begin+batch,lead.prompt-1);
            if (!lead.remaining || end<begin+64) continue;
            auto ids = lead.ids.begin();
            for (unsigned i=0; i<slots.size(); ++i) {
                auto &s = slots[i];
                if (i==src || !s.remaining || s.cached>begin) continue;
                int n = std::min(end,s.prompt-1);
                if (n<begin+64) continue;
                n = std::mismatch(ids,ids+n,s.ids.begin()).first-ids;
                if (n<begin+64) continue;
                followers |= uint64_t(1)<<i;
                end = n;
            }
            if (!followers) continue;
            for (int j=begin; j<end; ++j) rows[j-begin] = {unsigned(ids[j]), unsigned(j), src};
            lead.commit(end);
            for (unsigned i=0; i<slots.size(); ++i)
                if ((followers>>i)&1) slots[i].commit(end);
            return end-begin;
        }
        return 0;
    }

    int submit(uint64_t request, const int32_t *ids, int n, int limit, int stop = -1) {
        int best = -1, reused = -1;
        bool idle = true;
        for (int i = 0; i < int(slots.size()); ++i) {
            auto &s = slots[i];
            if (s.remaining) { idle = false; continue; }
            int k = s.prefix(ids, n);
            if (k > reused || (k == reused && s.cached < slots[best].cached)) {
                best = i;
                reused = k;
            }
        }
        if (best < 0) throw std::runtime_error("no free slot");
        source = -1;
        target = best;
        for (int i=0; i<int(slots.size()); ++i) {
            auto &other = slots[i];
            if (!other.remaining || other.cached<=reused) continue;
            int k = other.prefix(ids,n);
            if (k>reused && k>=InkPage) { source=i; reused=k; }
        }
        auto &s = slots[best];
        s.request = request;
        s.stop = stop;
        s.start = Slot::Clock::now();
        s.generated = 0;
        s.before = -1;
        s.copyOffset = 0;
        s.ids.assign(ids, ids+n);
        s.remaining = limit;
        s.prompt = n;
        s.cached = s.reused = reused;
        if (source>=0 || !reused) s.floor = reused;
        // On an idle GPU let requests still tokenizing the same long
        // document catch up. A running stream never waits for admission.
        if (!idle || slots.size() == 1) return 0;
        return n-reused >= 1024 ? 4000 : 500;
    }

    void cancel(uint64_t request) {
        for (auto &s : slots) if (s.request == request) s.remaining = 0;
    }

    template<class Forward>
    int advance(Completion *out, Forward forward) {
        int active = 0;
        bool decoding = false;
        for (auto &s : slots) {
            if (!s.remaining) continue;
            ++active;
            decoding |= s.generated > 0;
        }
        followers = 0;
        if (!active) return 0;
        if (active > 1 && !decoding) {
            if (int n = sharedPrompt()) {
                forward(rows, n, 0, 0, predictions);
                return 0;
            }
        }

        // Keep all rows requiring the vocabulary projection at the end.
        int n = 0, h = 0, drafts = 0, budget = batch/active;
        for (unsigned i = 0; i < slots.size(); ++i) {
            auto &s = slots[i];
            if (!s.remaining) continue;
            // Bound the delay a new prompt can add to a running stream.
            int chunk = decoding && !s.generated ? std::min(32, budget) : budget;
            int end = std::min(int(s.ids.size()), s.cached+chunk);
            int proposed = 0;
            for (int j = s.cached; j < end; ++j) {
                Token input{unsigned(s.ids[j]), unsigned(j), i};
                if (j+1 < int(s.ids.size())) {
                    rows[n++] = input;
                    continue;
                }
                int limit = std::min({InkCopy-1, budget-1, s.remaining-1});
                proposed = s.generated && limit ? s.propose(heads+h+1, i, limit, hasDraft) : 0;
                if (!proposed && hasDraft && s.generated && budget >= 8 && (limit >= 7 || (limit >= 1 && j+8<=capacity))) {
                    // Anchor plus seven mask tokens, contiguous at the end.
                    proposed = 7;
                    drafts += 8;
                    for (unsigned k=0; k<8; ++k)
                        heads[InkBatch-drafts+k] = {k ? unsigned(InkMask) : input.id, input.pos+k, i};
                } else {
                    heads[h] = input;
                    h += 1+proposed;
                }
            }
            s.commit(end,proposed);
        }
        std::copy_n(heads, h, rows+n);
        std::copy_n(heads+InkBatch-drafts, drafts, rows+n+h);
        h += drafts;
        forward(rows, n+h, h, drafts, predictions);
        for (int i=0; i<drafts; ++i) rows[n+h-drafts+i].id = predictions[h+i];

        auto now = Slot::Clock::now();
        int count = 0;
        for (int j = 0; j < h; ++j) {
            auto &x = rows[n+j];
            auto &s = slots[x.slot];
            // One mismatch invalidates this slot's entire speculative suffix.
            if (!s.remaining || x.pos+1 != s.ids.size()) continue;
            if (x.id != unsigned(s.ids.back())) {
                // A repeated edit may make the same substitution later.
                // Apply it to future copy proposals only, never to the target.
                if (j < h-drafts) {
                    s.before = x.id;
                    s.after = s.ids.back();
                }
                continue;
            }
            s.commit(s.ids.size());
            int id = predictions[j];
            --s.remaining;
            bool stopped = id == InkEOS || id == s.stop;
            if (stopped) s.remaining = 0;
            if (!s.generated) s.first = now;
            ++s.generated;
            using namespace std::chrono;
            int reason = stopped ? InkStop : s.remaining ? InkMore : InkLength;
            out[count++] = {s.request, id, reason, s.reused, s.generated,
                duration_cast<nanoseconds>(s.first-s.start).count(),
                duration_cast<nanoseconds>(now-s.first).count()};
            if (s.remaining) s.ids.push_back(id);
        }
        return count;
    }
};
