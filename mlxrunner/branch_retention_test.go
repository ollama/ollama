package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// A, B and C share 39,536 tokens. Only 38,912 end a compatible full batch.
// Reproduce the ordering of events, without loading weights or forcing OS pressure.
func TestAlignedWorkItemSwitch(t *testing.T) {
	const shared, want = 39536, 38912
	prompt := func(id int32, size int) []int32 {
		return append(slices.Repeat([]int32{1}, shared), slices.Repeat([]int32{id}, size-shared)...)
	}
	for _, mode := range []string{"keep_A", "drop_A", "drop_A_then_trim"} {
		t.Run(mode, func(t *testing.T) {
			pc := newRecurrentEnv().pc
			pc.caches = pc.caches[1:]
			pc.alignPrefill = true
			t.Cleanup(pc.close)
			// The fake implements whole-state Merge. Use the real recurrent type
			// just for CanMergeWithoutCopy, which tests whether the child has state.
			trim := func(idle bool) {
				for step := 0; step < 64; step++ {
					view := *pc
					view.caches = []cache.Cache{&cache.RecurrentCache{}}
					slots := []*prefixCache{&view}
					var idleSlots []*prefixCache
					if idle {
						idleSlots = slots
					}
					victim, _, ok := chooseColdHistory(slots, idleSlots, nil, true)
					if !ok {
						return
					}
					applyCacheEviction([]*prefixCache{pc}, victim)
				}
				t.Fatal("soft eviction did not converge")
			}
			finishAlignedPrefill(pc.begin(prompt(2, 67892), nil))
			b := pc.begin(prompt(3, 48550), nil)
			if len(b.inputs)-len(b.remaining) != 32768 {
				t.Fatal("unexpected initial reuse")
			}
			if mode != "keep_A" {
				trim(false)
				if len(pc.activePath[len(pc.activePath)-1].children) != 0 {
					t.Fatal("old suffix still present")
				}
			}
			finishAlignedPrefill(b)
			if mode == "drop_A_then_trim" {
				trim(true)
			}
			next := prompt(4, 48652)
			keys := pc.prefillPlan(len(next), nil).tag(pc.key(effectiveKeyTokens(next, nil)))
			_, matched := findBestMatch(pc.root, keys)
			s := pc.begin(next, nil)
			reused := len(next) - len(s.remaining)
			finishAlignedPrefill(s)
			t.Logf("C matched=%d cached=%d", matched, reused)
			if matched != shared || reused != want {
				t.Errorf("want matched=%d cached=%d", shared, want)
			}
		})
	}
}
