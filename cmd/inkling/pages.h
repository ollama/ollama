#pragma once
#include "runner.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

// One table for full attention and one for sliding windows. A physical page
// holds the same 128 positions for every layer in its group. The host
// tracks page IDs and the GPU reads their addresses directly.
struct PagePool {
    struct Range { unsigned first=0, end=0; };
    Range live[InkSlots]{};
    unsigned width=0, pitch=0, keep=0;
    std::vector<unsigned> table, refs, free;

    static unsigned pages(unsigned n) { return (n+InkPage-1)/InkPage; }

    void init(unsigned slots, unsigned context, unsigned count, unsigned layers, unsigned window) {
        width = pages(context);
        pitch = layers*InkPage;
        keep = window;
        table.resize(slots*width);
        refs.resize(slots*count);
        for (unsigned i=slots*count; i; --i) free.push_back(i-1);
    }

    unsigned *row(unsigned slot) { return table.data()+slot*width; }

    void release(unsigned i) {
        if (!--refs[i]) free.push_back(i);
    }

    void clear(unsigned slot) {
        auto &r = live[slot];
        for (unsigned j=r.first; j<r.end; ++j) release(row(slot)[j]);
        r = {};
    }

    void share(unsigned src, unsigned dst, unsigned n) {
        clear(dst);
        auto &r = live[dst];
        r = {live[src].first,pages(n)};
        for (unsigned j=r.first; j<r.end; ++j) {
            auto id = row(src)[j];
            row(dst)[j] = id;
            ++refs[id];
        }
    }

    // Map all writes, including proposals. An unaccepted suffix is never
    // read. Detach a shared page before modifying even one row on rewind.
    template<class Copy>
    bool write(unsigned slot, unsigned begin, unsigned end, Copy copy) {
        auto &r = live[slot];
        auto *p = row(slot);
        if (!begin) clear(slot);
        if (begin/InkPage<r.first || begin/InkPage>r.end || end>width*InkPage)
            throw std::runtime_error("invalid KV page range");
        unsigned floor = begin>keep ? (begin-keep)/InkPage : 0;
        while (r.first<floor) release(p[r.first++]);
        bool changed = false;
        for (unsigned j=begin/InkPage; j<pages(end); ++j) {
            bool held = j<r.end;
            if (held && refs[p[j]]==1) continue;
            if (free.empty()) throw std::runtime_error("KV page pool exhausted");
            unsigned id = free.back();
            if (held && j*InkPage<begin) copy(id,p[j]);
            free.pop_back();
            ++refs[id];
            if (held) release(p[j]);
            p[j] = id;
            r.end = std::max(r.end,j+1);
            changed = true;
        }
        return changed;
    }
};
