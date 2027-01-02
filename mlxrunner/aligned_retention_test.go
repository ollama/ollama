package mlxrunner

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

// Exercise one soft eviction decision without creating actual memory pressure.
func TestAlignedRetentionOnAppend(t *testing.T) {
	for _, mode := range []string{"baseline", "admission", "idle"} {
		t.Run(mode, func(t *testing.T) {
			pc := newRecurrentEnv().pc
			pc.caches = pc.caches[1:] // Only the fake recurrent layer.
			pc.alignPrefill = true
			t.Cleanup(pc.close)

			prompt := slices.Repeat([]int32{1}, 4400)
			longer := append(slices.Clone(prompt), 2, 3, 4)
			finishAlignedPrefill(pc.begin(prompt, nil))

			var ends []int
			for _, n := range pc.activePath {
				ends = append(ends, n.endOffset)
			}
			if !slices.Equal(ends, []int{0, 4096, 4396, 4400}) {
				t.Fatalf("unexpected initial path %v", ends)
			}
			if mode != "baseline" {
				var preferred map[*trieNode]int
				if mode == "admission" {
					scheduler := &batchScheduler{slots: []*batchSlot{{cache: pc}}}
					preferred = scheduler.matchingHistory(request{Tokens: longer}, 0)
				}
				// CanMergeWithoutCopy rejects unknown layer types. For selection only,
				// use the production recurrent type (its gate just checks child != nil).
				// The test double owns all data and implements the same whole-state merge.
				view := *pc
				view.caches = []cache.Cache{&cache.RecurrentCache{}}
				slots := []*prefixCache{&view}
				victim, _, ok := chooseColdHistory(slots, slots, preferred, true)
				if ok {
					node := pc.root
					for _, i := range victim.Path {
						node = node.children[i]
					}
					t.Logf("soft eviction at %d", node.endOffset)
					applyCacheEviction([]*prefixCache{pc}, victim)
				}
			}

			keys := pc.prefillPlan(len(longer), nil).tag(pc.key(effectiveKeyTokens(longer, nil)))
			_, matched := findBestMatch(pc.root, keys)
			s := pc.begin(longer, nil)
			reused := len(longer) - len(s.remaining)
			finishAlignedPrefill(s)
			t.Logf("matched=%d cached=%d", matched, reused)
			if matched != 4096 || reused != 4096 {
				t.Fatalf("extended prompt matched %d and reused %d, want 4096 for both", matched, reused)
			}
		})
	}
}
