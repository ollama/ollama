#include "../schedule.h"
#include <cassert>
#include <cstring>
#include "../model.h"
#include "../gguf.h"

static void testBlocks() {
    uchar a[36]{};
    a[1] = 0x3c; // FP16 1.0
    a[2] = 0xf0;
    assert(ggValue(a,IQ,0) == -127 && ggValue(a,IQ,16) == 113);
    assert(ggValue(a,Q4,0) == -8 && ggValue(a,Q4,16) == 7);
    assert(ggValue(a,Q8,0) == -16);
    a[19] = 0x40;
    assert(ggValue(a,Q4,32) == -16);

    uchar five[44]{};
    five[23] = 0x3c;
    five[24] = 1;
    five[27] = 0x80;
    five[28] = 0xf2;
    five[43] = 0xf0;
    assert(ggValue(five,Q5,32) == 2 && ggValue(five,Q5,48) == -1);
    assert(ggValue(five,Q5,47) == -16 && ggValue(five,Q5,63) == 15);

    // Groups 0 and 4 share the high bits of their scales and minima.
    uchar k[176]{};
    k[1] = k[3] = 0x3c;
    k[4] = 0x82;
    k[8] = 0x43;
    k[12] = 0x54;
    k[16] = 0x11;
    k[80] = k[112] = 3;
    assert(ggValue(k,Q4K,0) == -1);
    assert(ggValue(k,Q4K,128) == 36*3-21);
    assert(ggValue(k,Q5K,128) == 36*19-21);

    uchar q[210]{};
    q[127] = 0x70;
    q[191] = 0xc0;
    q[207] = 0xfe;
    q[209] = 0x3c;
    assert(ggValue(q,Q6K,255) == -2*(55-32));
}

int main() {
    testBlocks();
    // The first two prompt tails return for logits after a third slot.
    // Rows of a slot are ordered by position but can be separated in memory.
    Token mixed[] = {{1,5,63}, {2,6,63}, {3,3,0}, {4,0,7}, {5,7,63}, {6,4,0}};
    assert(historyRows(mixed,6)==3);
    assert(mixed[0].slotFirst==0 && mixed[0].slotCount==3);
    assert(mixed[1].slotFirst==2 && mixed[1].slotCount==2);
    assert(mixed[2].slotFirst==3 && mixed[2].slotCount==1);

    Scheduler s;
    s.slots.resize(2);
    Completion out[InkBatch];
    int32_t shortPrompt[] = {9}, longPrompt[InkBatch+1]{};
    assert(s.submit(47, shortPrompt, 1, 2) == 500);
    assert(s.submit(74, longPrompt, InkBatch+1, 1) == 0);
    int calls = 0;
    auto step = [&](Token *x, int n, int h, int, int32_t *ids) {
        auto &last = x[n-1];
        assert(n <= InkBatch && h == 1);
        if (++calls == 1) assert(last.slot == 0 && last.id == 9 && n == InkBatch/2+1);
        if (calls == 2) assert(n == 33 && last.slot == 0 && last.id == 10 && last.pos == 1);
        if (calls == 3) assert(last.slot == 1 && last.pos == InkBatch);
        ids[0] = last.id+1;
    };
    assert(s.advance(out, step) == 1 && out[0].id == 10 && out[0].request == 47);
    assert(s.advance(out, step) == 1 && out[0].reason == InkLength);
    assert(s.advance(out, step) == 1 && out[0].id == 1 && out[0].request == 74);
    assert(s.submit(99, longPrompt, InkBatch+1, 1) == 500);
    assert(s.slots[1].reused == InkBatch);
    s.cancel(99);
    longPrompt[0] = 42;
    assert(s.submit(100, longPrompt, InkBatch+1, 1) == 4000);
    s.cancel(100);
    assert(s.advance(out, step) == 0 && calls == 3);

    Slot slot;
    slot.ids.assign(InkRewind+100, 0);
    slot.commit(slot.ids.size());
    assert(slot.prefix(slot.ids.data(), 101) == 100);
    slot.commit(110);
    assert(slot.prefix(slot.ids.data(), 100) == 0);

    // Match one draft token, reject the second, then stop. No later
    // prediction from that same block should be emitted or reused.
    int32_t prompt[] = {1,2,3,4,5,6,7,8,1,2,3};
    s.submit(23, prompt, 11, 10);
    calls = 0;
    auto predict = [&](Token *x, int n, int h, int, int32_t *ids) {
        if (++calls == 1) ids[0] = 4;
        else if (calls == 2) {
            assert(n == h && h >= 4 && x[1].id == 5 && x[2].id == 6);
            ids[0] = 5;
            ids[1] = 9;
        } else {
            assert(n >= 1 && x[0].id == 9 && x[0].pos == 13);
            ids[0] = 200006;
        }
    };
    assert(s.advance(out, predict) == 1);
    assert(s.advance(out, predict) == 2 && out[1].id == 9);
    assert(s.advance(out, predict) == 1 && out[0].reason == InkStop);
    assert(out[0].request == 23 && out[0].generated == 4 && out[0].decode_ns >= 0);

    // Speculative verification handles each request independently, even when
    // a different request stops in the middle of its eight-row block.
    Scheduler both;
    both.hasDraft = true;
    both.slots.resize(2);
    both.submit(401, shortPrompt, 1, 9);
    both.submit(402, shortPrompt, 1, 9);
    auto initial = [](Token *, int n, int h, int drafts, int32_t *ids) {
        assert(n == 2 && h == 2 && !drafts);
        ids[0] = 10;
        ids[1] = 20;
    };
    assert(both.advance(out, initial) == 2);
    auto verify = [](Token *x, int n, int h, int drafts, int32_t *ids) {
        assert(n == 16 && h == 16 && drafts == 16);
        for (int i=0; i<n; ++i) {
            int value = (x[i].slot ? 20 : 10) + i%8;
            assert(x[i].pos == i%8+1 && x[i].id == (i%8 ? 200056 : value));
            ids[i+h] = value;
            ids[i] = value == 21 ? 200006 : value+1;
        }
    };
    assert(both.advance(out,verify) == 10);
    assert(both.slots[0].cached == 9 && both.slots[1].cached == 3);
    int stopped = 0, limited = 0;
    for (int i=0; i<10; ++i) {
        if (out[i].reason == InkStop) stopped = out[i].request;
        if (out[i].reason == InkLength) limited = out[i].request;
    }
    assert(stopped == 402 && limited == 401);

    // A confidence cut can discard a suffix even when its first token
    // would have matched. The next anchor must be the target's token.
    both.submit(403, shortPrompt, 1, 9);
    auto cut = [](Token *x, int n, int h, int drafts, int32_t *ids) {
        if (!drafts) { ids[0] = 10; return; }
        assert(n == 8 && h == 8 && drafts == 8 && x[0].id == 10);
        for (int i=0; i<8; ++i) {
            ids[h+i] = i<2 ? 10+i : -1;
            ids[i] = 11+i;
        }
    };
    assert(both.advance(out,cut) == 1);
    assert(both.advance(out,cut) == 2 && out[1].id == 12);
    assert(both.advance(out,[](Token *x, int, int, int, int32_t *ids) {
        assert(x[0].id == 12 && x[0].pos == 3);
        ids[8] = 12;
        ids[0] = InkEOS;
    }) == 1 && out[0].reason == InkStop);

    // A frame boundary can end a direct answer without ending a tool turn.
    both.submit(501, shortPrompt, 1, 2, 200010);
    both.submit(502, shortPrompt, 1, 2);
    assert(both.advance(out, [](Token *, int, int, int, int32_t *ids) {
        ids[0] = ids[1] = 200010;
    }) == 2);
    for (int i=0; i<2; ++i) assert(out[i].reason == (out[i].request==501 ? InkStop : InkMore));

    // Share only the common input, then resume independent prompts.
    Scheduler share;
    share.slots.resize(2);
    share.batch = 128;
    std::vector<int32_t> a(share.batch+81, 7), b = a;
    b.back() = 8;
    share.submit(1, a.data(), a.size(), 1);
    share.submit(2, b.data(), b.size(), 1);
    calls = 0;
    auto prefill = [&](Token *x, int n, int h, int drafts, int32_t *ids) {
        assert(!drafts);
        if (++calls <= 2) {
            assert(!h && share.followers == 2);
            assert(n == (calls == 1 ? share.batch : 80));
            assert(x[0].slot == 0 && x[0].pos == (calls-1)*share.batch);
        } else {
            assert(n == 2 && h == 2 && !share.followers);
            ids[0] = x[0].id;
            ids[1] = x[1].id;
        }
    };
    assert(share.advance(out,prefill) == 0);
    assert(share.advance(out,prefill) == 0);
    assert(share.advance(out,prefill) == 2);
    assert(out[0].id == 7 && out[1].id == 8);

    // Learn a one-token substitution, then immediately resume copying.
    // A second occurrence is only a proposal. The target can still reject it.
    Slot edit;
    for (int i=0; i<64; ++i) edit.ids.push_back(i);
    edit.prompt = edit.ids.size();
    edit.ids[25] = 16;
    edit.ids.insert(edit.ids.end(), {0,1,2,3});
    Token proposed[InkCopy];
    assert(edit.propose(proposed, 0, InkCopy, true) == 0);
    for (int i=4; i<16; ++i) edit.ids.push_back(i);
    assert(edit.propose(proposed, 0, InkCopy, true) == 48 && proposed[0].id == 16);
    edit.before = 16;
    edit.after = 99;
    edit.ids.push_back(99);
    assert(edit.propose(proposed, 0, InkCopy, true) == 47);
    assert(proposed[0].id == 17 && proposed[8].id == 99);
}
