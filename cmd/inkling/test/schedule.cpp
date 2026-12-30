#include "../schedule.h"
#include <cassert>

int main() {
    Scheduler s;
    s.slots.resize(2);
    Completion out[InkBatch];
    int reuse;
    int32_t shortPrompt[] = {9}, longPrompt[InkBatch+1]{};
    assert(s.submit(shortPrompt, 1, 2, reuse) == 0);
    assert(s.submit(longPrompt, InkBatch+1, 1, reuse) == 1);
    int calls = 0;
    auto step = [&](Token *x, int n, int h, int32_t *ids) {
        auto &last = x[n-1];
        assert(n <= InkBatch && h == 1);
        if (++calls == 1) assert(last.slot == 0 && last.id == 9 && n == InkBatch/2+1);
        if (calls == 2) assert(last.slot == 0 && last.id == 10 && last.pos == 1);
        if (calls == 3) assert(last.slot == 1 && last.pos == InkBatch);
        ids[0] = last.id+1;
    };
    assert(s.advance(0, out, step) == 1 && out[0].id == 10);
    assert(s.advance(0, out, step) == 1 && out[0].reason == InkLength);
    assert(s.advance(0, out, step) == 1 && out[0].id == 1);
    assert(s.submit(longPrompt, InkBatch+1, 1, reuse) == 1 && reuse == InkBatch);
    assert(s.advance(2, out, step) == 0 && calls == 3);

    auto &slot = s.slots[1];
    slot.ids.assign(InkRewind+100, 0);
    slot.commit(slot.ids.size());
    assert(slot.prefix(slot.ids.data(), 101) == 100);
    slot.commit(110);
    assert(slot.prefix(slot.ids.data(), 100) == 0);

    // Match one draft token, reject the second, then stop. No later
    // prediction from that same block should be emitted or reused.
    int32_t prompt[] = {1,2,3,4,5,6,7,8,1,2,3};
    assert(s.submit(prompt, 11, 10, reuse) == 0);
    calls = 0;
    auto predict = [&](Token *x, int n, int h, int32_t *ids) {
        if (++calls == 1) ids[0] = 4;
        else if (calls == 2) {
            assert(n == h && h >= 4 && x[1].id == 5 && x[2].id == 6);
            ids[0] = 5;
            ids[1] = 9;
        } else {
            assert(n == 1 && x[0].id == 9 && x[0].pos == 13);
            ids[0] = 200006;
        }
    };
    assert(s.advance(0, out, predict) == 1);
    assert(s.advance(0, out, predict) == 2 && out[1].id == 9);
    assert(s.advance(0, out, predict) == 1 && out[0].reason == InkStop);
}
