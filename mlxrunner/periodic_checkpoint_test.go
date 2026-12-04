package mlxrunner

import (
	"math"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestPeriodicCheckpointFirstFallbackAfterTimer(t *testing.T) {
	const baseEnd, residueEnd, firstEnd, resumeEnd = 3015, 4513, 8191, 9007
	const terminalEnd, promptEnd, decodeEnd = 12000, 12005, 12068
	for _, tc := range []struct {
		name           string
		guard          bool
		match, restore int
	}{
		{name: "guarded", guard: true, match: firstEnd, restore: firstEnd},
		{name: "unguarded_control", match: residueEnd, restore: baseEnd},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.GPUIsAvailable() {
				t.Skip("GPU allocator counters required")
			}
			kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
			pc := newPrefixCache([]cache.Cache{kv, rec})
			defer pc.close()
			pc.draftLookahead = 1
			conv := seq(1, decodeEnd+1)
			caches := []*prefixCache{pc}
			preferred := map[*trieNode]int{} // A request with no matching history.

			seed := pc.begin(conv[:residueEnd+1], nil)
			seed.schedulePrefillSnapshots([]int{baseEnd + 1, residueEnd + 1})
			feedNativeCheckpoint(kv, rec, conv[:baseEnd])
			feedNativeCheckpoint(kv, rec, conv[baseEnd:residueEnd])
			seed.attachPrefillSnapshots()
			residue := pc.activePath[len(pc.activePath)-1]
			removeRecurrentSnapshot(pc, residue)
			// Materialized older KV keeps the pre-periodic edges out of the
			// copy-free victim order and preserves the 3,015 control fallback.
			pc.freeAll()

			capture := pc.begin(conv[:resumeEnd+5], nil)
			if got := pc.minCacheOffset(); got != baseEnd {
				t.Fatalf("setup restored %d, want %d", got, baseEnd)
			}
			capture.pendingSnapshots = nil // Keep the earlier KV-only residue.
			capture.scheduleGenerationSnapshots()
			feedNativeCheckpoint(kv, rec, conv[baseEnd:firstEnd])
			feedNativeCheckpoint(kv, rec, conv[firstEnd:resumeEnd])
			capture.attachPrefillSnapshots()
			first := pc.activePath[len(pc.activePath)-2]
			if first.endOffset != firstEnd || !pc.guardsPeriodicCheckpoint(first) {
				t.Fatal("setup requires the first planned periodic capture on the live path")
			}
			row := first.snapshots[1]
			if got := lookupCheckpointPrefix(pc, conv[:10511]); got != resumeEnd {
				t.Fatalf("initial lookup restored %d, want %d", got, resumeEnd)
			}
			if _, victim, _ := oldestColdHistory(caches, nil, nil, false); victim != first {
				t.Fatal("unguarded timer would not merge away the first periodic row")
			}
			if tc.guard {
				trimHistory(caches, nil, preferred, discover.MemoryHeadroom{}, math.MaxInt64/2)
				if first.endOffset != firstEnd || first.snapshots[1] != row {
					t.Fatal("busy timer lost the first periodic row")
				}
			} else if !evictColdHistory(caches, nil, nil, false) || nodeExistsAtOffset(pc.root, firstEnd) {
				t.Fatal("unguarded timer did not merge away the first periodic row")
			}

			later := pc.begin(conv[:promptEnd], nil)
			later.scheduleGenerationSnapshots()
			feedNativeCheckpoint(kv, rec, conv[resumeEnd:terminalEnd])
			later.attachPrefillSnapshots()
			feedNativeCheckpoint(kv, rec, conv[terminalEnd:decodeEnd])
			later.outputs = conv[promptEnd:]
			later.close()
			// Merge the two terminal snapshots and remove the remaining tail.
			for range 3 {
				if !evictColdHistory(caches, caches, preferred, true) {
					t.Fatal("idle trim ran out of later history")
				}
			}
			if tc.guard {
				trimHistory(caches, caches, preferred, discover.MemoryHeadroom{}, math.MaxInt64/2)
				if pc.activePath[len(pc.activePath)-1] != first || pc.minCacheOffset() != decodeEnd {
					t.Fatal("idle timer did not stop at the first periodic boundary below the live offset")
				}
			}
			if _, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(conv, nil))); matched != tc.match {
				t.Fatalf("later request matched %d, want %d", matched, tc.match)
			}
			if got := lookupCheckpointPrefix(pc, conv); got != tc.restore {
				t.Fatalf("later fallback restored %d, want %d", got, tc.restore)
			}
			if tc.guard {
				pc.begin([]int32{-1, -2}, nil)
				if !evictColdHistory(caches, nil, preferred, true) || nodeExistsAtOffset(pc.root, firstEnd) {
					t.Fatal("first periodic row stayed protected after leaving the live path")
				}
			}
		})
	}
}

func TestPeriodicCheckpointDeepestFallbackAfterBranchGuard(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		const firstEnd, oldBranchEnd, secondEnd, branchEnd = 8191, 14999, 16383, 16497
		const initialTerminal, initialPrompt, initialDecode = 16502, 16507, 16570
		const branchTerminal, branchPrompt, branchDecode = 18000, 18005, 18069
		const nextMatch, nextPromptEnd = 20991, 22499
		kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
		pc := newPrefixCache([]cache.Cache{kv, rec})
		defer pc.close()
		pc.draftLookahead = 1
		caches := []*prefixCache{pc}
		preferred := map[*trieNode]int{}
		trim := func(idle []*prefixCache) {
			trimHistory(caches, idle, preferred, discover.MemoryHeadroom{}, math.MaxInt64/2)
		}
		conv := seq(1, nextPromptEnd)

		initialTokens := slices.Clone(conv[:initialDecode+1])
		initialTokens[branchEnd+1] = -1 // With lookahead, the next prompt matches through branchEnd.
		initial := pc.begin(initialTokens[:initialPrompt], nil)
		initial.pendingSnapshots = []pendingSnapshot{{offset: oldBranchEnd, branch: true}}
		initial.scheduleGenerationSnapshots()
		start := 0
		for _, end := range []int{firstEnd, oldBranchEnd, secondEnd, initialTerminal} {
			feedNativeCheckpoint(kv, rec, initialTokens[start:end])
			start = end
		}
		initial.attachPrefillSnapshots()
		first, oldBranch, second := pc.activePath[1], pc.activePath[2], pc.activePath[3]
		if first.endOffset != firstEnd || second.endOffset != secondEnd ||
			!pc.guardsPeriodicCheckpoint(first) || !pc.guardsPeriodicCheckpoint(second) {
			t.Fatal("initial prefill did not protect both periodic captures")
		}
		firstRow := first.snapshots[1]
		row := second.snapshots[1]
		second.lastUsed = time.Time{}
		if _, victim, _ := oldestColdHistory(caches, nil, nil, false); victim != second {
			t.Fatal("the unprotected busy trim would not select the 16,383 row")
		}
		trim(nil)
		if !pc.guardsCheckpoint(oldBranch) || second.endOffset != secondEnd || second.snapshots[1] != row {
			t.Fatal("busy trim lost the initial branch or deepest periodic row")
		}
		feedNativeCheckpoint(kv, rec, initialTokens[initialTerminal:initialDecode])
		initial.outputs = initialTokens[initialPrompt:]
		initial.close()

		// The diverging prompt restores the existing deepest periodic row.
		diverging := pc.begin(conv[:branchPrompt], nil)
		if pc.minCacheOffset() != secondEnd || len(diverging.pendingSnapshots) != 1 || diverging.pendingSnapshots[0].offset != branchEnd {
			t.Fatal("diverging prompt did not restore 16,383 and schedule the 16,497 branch capture")
		}
		diverging.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, conv[secondEnd:branchEnd])
		feedNativeCheckpoint(kv, rec, conv[branchEnd:branchTerminal])
		diverging.attachPrefillSnapshots()
		marked := protectedCheckpoints(pc)
		if len(marked) != 1 || marked[0].endOffset != branchEnd {
			t.Fatal("diverging prompt did not install the branch marker at 16,497")
		}
		branch := marked[0]
		// Rotation merges the previous branch edge into the periodic boundary.
		second = branch.parent
		if second != oldBranch || second.protected || second.endOffset != secondEnd ||
			second.snapshots[1] != row || !pc.guardsPeriodicCheckpoint(second) {
			t.Fatal("branch rotation lost the 16,383 row or its guard")
		}
		trim(nil)
		if !pc.guardsCheckpoint(branch) {
			t.Fatal("busy trim lost the new branch guard")
		}
		feedNativeCheckpoint(kv, rec, conv[branchTerminal:branchDecode])
		diverging.outputs = conv[branchPrompt : branchDecode+1]
		diverging.close()
		trim(caches)
		if pc.activePath[len(pc.activePath)-1] != branch || pc.minCacheOffset() != branchDecode {
			t.Fatal("idle trim did not stop at the guarded branch frontier")
		}

		// An exact restore consumes the fresh branch guard. The busy trim can
		// then shed the recurrent row while keeping the KV edge.
		const exactTerminal, exactPrompt, exactDecode = 19498, 19503, 19566
		exact := pc.begin(conv[:exactPrompt], nil)
		if pc.minCacheOffset() != branchEnd || len(exact.pendingSnapshots) != 0 || pc.guardCheckpointUntilLookup {
			t.Fatal("exact branch restore did not consume the guard")
		}
		exact.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, conv[branchEnd:exactTerminal])
		exact.attachPrefillSnapshots()
		trim(nil)
		if branch.protected || (branch.endOffset == branchEnd && len(branch.snapshots) > 1 && branch.snapshots[1] != nil) {
			t.Fatal("busy trim did not reclaim the branch row after its lookup")
		}
		if first.endOffset != firstEnd || first.snapshots[1] != firstRow ||
			second.endOffset != secondEnd || second.snapshots[1] != row {
			t.Fatal("busy trim lost a periodic row")
		}
		feedNativeCheckpoint(kv, rec, conv[exactTerminal:exactDecode])
		exact.outputs = conv[exactPrompt : exactDecode+1]
		exact.close()
		trim(caches)
		if pc.activePath[len(pc.activePath)-1] != second || pc.minCacheOffset() != exactDecode ||
			nodeExistsAtOffset(pc.root, branchEnd) {
			t.Fatal("idle trim did not stop at the 16,383 frontier")
		}

		const laterTerminal, laterPrompt, laterDecode = 20996, 21001, 21064
		later := pc.begin(conv[:laterPrompt], nil)
		if pc.minCacheOffset() != secondEnd || len(later.pendingSnapshots) != 0 {
			t.Fatal("later prompt did not resume at the periodic frontier")
		}
		later.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, conv[secondEnd:laterTerminal])
		later.attachPrefillSnapshots()
		feedNativeCheckpoint(kv, rec, conv[laterTerminal:laterDecode])
		later.outputs = conv[laterPrompt : laterDecode+1]
		later.close()

		// Compression can trim the idle interior while retaining the final
		// edge, so the next match still extends beyond 16,383.
		memory := discover.MemoryHeadroom{AvailableRAM: math.MaxInt64 / 2, ReclaimBytes: math.MaxInt64 / 2}
		trimHistory(caches, caches, preferred, memory, 0)
		if nodeExistsAtOffset(pc.root, laterTerminal) {
			t.Fatal("idle compression did not merge away the terminal snapshot")
		}

		next := slices.Clone(conv)
		next[nextMatch+1] = -1
		if _, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(next, nil))); matched != nextMatch {
			t.Fatalf("next prompt matched %d, want %d", matched, nextMatch)
		}
		if got := lookupCheckpointPrefix(pc, next); got != secondEnd {
			t.Fatalf("next prompt restored %d, want %d", got, secondEnd)
		}
	})
}

func TestPeriodicCheckpointUnrelatedAdmissionPreservesFreshBranchDuringDecode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		const firstEnd, previousBranchEnd, previousTerminal = 8191, 12003, 13506
		const branchEnd, terminalEnd, promptEnd, decodeEnd = 13501, 15004, 15009, 15072
		const lookupMatch, lookupPromptEnd = 14999, 16507
		kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
		pc := newPrefixCache([]cache.Cache{kv, rec})
		defer pc.close()
		pc.draftLookahead = 1
		caches := []*prefixCache{pc}
		conv := seq(1, lookupPromptEnd)

		previousTokens := slices.Clone(conv[:previousTerminal+5])
		previousTokens[branchEnd+1] = -1
		previous := pc.begin(previousTokens, nil)
		previous.pendingSnapshots = []pendingSnapshot{{offset: previousBranchEnd, branch: true}}
		previous.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, previousTokens[:firstEnd])
		feedNativeCheckpoint(kv, rec, previousTokens[firstEnd:previousBranchEnd])
		feedNativeCheckpoint(kv, rec, previousTokens[previousBranchEnd:previousTerminal])
		previous.attachPrefillSnapshots()
		previous.close()

		currentTokens := slices.Clone(conv[:decodeEnd+1])
		currentTokens[lookupMatch+1] = -1
		current := pc.begin(currentTokens[:promptEnd], nil)
		if pc.minCacheOffset() != previousBranchEnd || len(current.pendingSnapshots) != 1 ||
			current.pendingSnapshots[0].offset != branchEnd || !current.pendingSnapshots[0].branch {
			t.Fatal("partial match did not restore 12,003 and schedule the 13,501 branch capture")
		}
		if !evictColdHistory(caches, nil, nil, true) || nodeExistsAtOffset(pc.root, previousTerminal) {
			t.Fatal("prefill trim did not remove the previous request's terminal leaf")
		}
		current.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, currentTokens[previousBranchEnd:branchEnd])
		feedNativeCheckpoint(kv, rec, currentTokens[branchEnd:terminalEnd])
		current.attachPrefillSnapshots()
		marked := protectedCheckpoints(pc)
		if len(marked) != 1 || marked[0].endOffset != branchEnd || nodeExistsAtOffset(pc.root, previousBranchEnd) {
			t.Fatal("new capture did not rotate the branch marker to 13,501")
		}
		branch := marked[0]
		first := branch.parent
		if first.endOffset != firstEnd || !pc.guardsPeriodicCheckpoint(first) || !pc.guardsCheckpoint(branch) {
			t.Fatal("setup requires both the periodic and the fresh branch guards")
		}
		firstRow, branchRow := first.snapshots[1], branch.snapshots[1]

		feedNativeCheckpoint(kv, rec, currentTokens[terminalEnd:decodeEnd])
		current.outputs = currentTokens[promptEnd:]
		// An unrelated admission has no matching history. Clear only the branch
		// guard for the control selection.
		preferred := map[*trieNode]int{}
		armed := pc.guardCheckpointUntilLookup
		pc.guardCheckpointUntilLookup = false
		_, victim, _ := oldestColdHistory(caches, nil, preferred, true)
		pc.guardCheckpointUntilLookup = armed
		if victim != branch || !pc.checkpointMergeWithoutCopy(branch) {
			t.Fatal("admission trim would not merge away 13,501 with the branch guard absent")
		}
		// A workspace reserve puts the live allocation over the soft budget.
		trimHistory(caches, nil, preferred, discover.MemoryHeadroom{}, math.MaxInt64/2)
		if branch.endOffset != branchEnd || branch.snapshots[1] != branchRow || !pc.guardsCheckpoint(branch) {
			t.Fatal("admission trim lost the guarded 13,501 row")
		}
		if first.endOffset != firstEnd || first.snapshots[1] != firstRow || !pc.guardsPeriodicCheckpoint(first) {
			t.Fatal("admission trim lost the first periodic row")
		}
		if _, victim, _ := oldestColdHistory(caches, nil, preferred, true); victim != nil {
			t.Fatalf("admission trim should have no soft eviction candidate, got offset %d", victim.endOffset)
		}
		current.close()

		if _, matched := findBestMatch(pc.root, pc.key(effectiveKeyTokens(conv, nil))); matched != lookupMatch {
			t.Fatalf("next prompt matched %d, want %d", matched, lookupMatch)
		}
		if got := lookupCheckpointPrefix(pc, conv); got != branchEnd || pc.guardCheckpointUntilLookup {
			t.Fatalf("next lookup restored %d and left guard armed=%v, want %d and a consumed guard", got, pc.guardCheckpointUntilLookup, branchEnd)
		}
	})
}

func TestPeriodicCheckpointDeepestMovesOnCapture(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const firstEnd, secondEnd, thirdEnd = 8191, 16383, 24575
		const earlierTerminal, laterTerminal = 16502, 24600
		kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
		pc := newPrefixCache([]cache.Cache{kv, rec})
		defer pc.close()
		pc.draftLookahead = 1
		conv := seq(1, laterTerminal+5)
		s := pc.begin(conv[:earlierTerminal+5], nil)
		s.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, conv[:firstEnd])
		feedNativeCheckpoint(kv, rec, conv[firstEnd:secondEnd])
		feedNativeCheckpoint(kv, rec, conv[secondEnd:earlierTerminal])
		s.attachPrefillSnapshots()
		first, second := pc.activePath[1], pc.activePath[2]
		if !pc.guardsPeriodicCheckpoint(first) || !pc.guardsPeriodicCheckpoint(second) {
			t.Fatal("setup requires the first and second periodic rows to be guarded")
		}

		later := pc.begin(conv, nil)
		if pc.minCacheOffset() != earlierTerminal {
			t.Fatal("setup did not restore the earlier terminal row")
		}
		later.scheduleGenerationSnapshots()
		feedNativeCheckpoint(kv, rec, conv[earlierTerminal:thirdEnd])
		feedNativeCheckpoint(kv, rec, conv[thirdEnd:laterTerminal])
		later.attachPrefillSnapshots()
		third := pc.activePath[len(pc.activePath)-2]
		if third.endOffset != thirdEnd || !pc.guardsPeriodicCheckpoint(third) ||
			pc.guardsPeriodicCheckpoint(second) || !pc.guardsPeriodicCheckpoint(first) {
			t.Fatal("the deepest guard did not move from 16,383 to 24,575 while keeping 8,191")
		}
		second.lastUsed = time.Time{}
		if !evictColdHistory([]*prefixCache{pc}, nil, nil, true) || nodeExistsAtOffset(pc.root, secondEnd) ||
			!pc.guardsPeriodicCheckpoint(first) || !pc.guardsPeriodicCheckpoint(third) {
			t.Fatal("busy trim did not evict the old deepest row while preserving both guards")
		}
	})
}

func TestPeriodicCheckpointRetentionOverrides(t *testing.T) {
	const firstEnd, secondEnd = prefillSnapshotInterval, 2 * prefillSnapshotInterval
	const terminalEnd = secondEnd + 6
	for _, name := range []string{"hard_shortfall", "observation_failure", "static_limit"} {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			if name == "hard_shortfall" && !mlx.GPUIsAvailable() {
				t.Skip("GPU allocator counters required")
			}
			kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
			pc := newPrefixCache([]cache.Cache{kv, rec})
			defer pc.close()
			conv := seq(1, terminalEnd+4)
			s := pc.begin(conv, nil)
			s.pendingSnapshots = []pendingSnapshot{{offset: firstEnd - 1}}
			s.scheduleGenerationSnapshots()
			feedNativeCheckpoint(kv, rec, conv[:firstEnd-1])
			feedNativeCheckpoint(kv, rec, conv[firstEnd-1:firstEnd])
			feedNativeCheckpoint(kv, rec, conv[firstEnd:secondEnd])
			feedNativeCheckpoint(kv, rec, conv[secondEnd:terminalEnd])
			s.attachPrefillSnapshots()
			first := pc.root.children[0]
			if first.endOffset != firstEnd || !pc.guardsPeriodicCheckpoint(first) {
				t.Fatal("first periodic capture lost its guard when its parent merged into it")
			}
			second := pc.activePath[len(pc.activePath)-2]
			if second.endOffset != secondEnd || !pc.guardsPeriodicCheckpoint(second) {
				t.Fatal("setup requires the deeper periodic row to be guarded")
			}
			caches := []*prefixCache{pc}
			rowBytes := first.snapshotBytes()
			switch name {
			case "hard_shortfall":
				trimHistory(caches, caches, map[*trieNode]int{}, discover.MemoryHeadroom{}, math.MaxInt64/2)
				if pc.activePath[len(pc.activePath)-1] != second || pc.minCacheOffset() != terminalEnd {
					t.Fatal("setup requires the guarded idle frontier below the live offset")
				}
				// A one-row shortfall would restore the guards after the first
				// eviction even if usage remains above the reserve-based target.
				shortfall := -rowBytes - second.snapshotBytes()
				trimHistory(caches, caches, nil, discover.MemoryHeadroom{FreeMemoryAboveTarget: &shortfall}, math.MaxInt64/2)
			case "observation_failure":
				// Set the fallback budget to one row without allocating more slots.
				scheduler := &batchScheduler{r: &Runner{parallel: int(maxPagedOutBytes / rowBytes)}}
				scheduler.trimSnapshotsAfterObservationFailure(caches, nil, -1)
			case "static_limit":
				pc.limitBytes = rowBytes
				pc.enforceEvictionPolicy()
			}
			for _, end := range []int{firstEnd, secondEnd} {
				if nodeExistsAtOffset(pc.root, end) {
					t.Fatalf("%s did not evict the periodic row at %d", name, end)
				}
			}
		})
	}
}

func TestPeriodicCheckpointPureKVVictimOrder(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const firstEnd, secondEnd, terminalEnd = 8191, 16383, 16502
		pc := newPrefixCache([]cache.Cache{cache.NewKVCache()})
		defer pc.close()
		pc.draftLookahead = 1
		conv := seq(1, terminalEnd+5)
		s := pc.begin(conv, nil)
		s.scheduleGenerationSnapshots()
		feedNativeRetention(pc, conv[:firstEnd])
		feedNativeRetention(pc, conv[firstEnd:secondEnd])
		feedNativeRetention(pc, conv[secondEnd:terminalEnd])
		s.attachPrefillSnapshots()
		first := pc.root.children[0]
		second := first.children[0]
		if first.periodic != periodicCaptureNone || second.periodic != periodicCaptureNone {
			t.Fatal("pure-KV captures should be scheduled as ordinary checkpoints")
		}
		first.lastUsed = time.Time{}
		caches := []*prefixCache{pc}
		preferred := map[*trieNode]int{}
		for _, end := range []int{firstEnd, secondEnd} {
			if _, victim, _ := oldestColdHistory(caches, nil, preferred, true); victim != first || victim.endOffset != end {
				t.Fatalf("pure-KV victim order did not select %d", end)
			}
			if !evictColdHistory(caches, nil, preferred, true) || nodeExistsAtOffset(pc.root, end) {
				t.Fatalf("pure-KV trim did not merge away %d", end)
			}
		}
	})
}

func TestPeriodicCheckpointExcludedCacheLayouts(t *testing.T) {
	const periodicEnd = prefillSnapshotInterval
	for _, name := range []string{"recurrent_only", "hybrid_with_rotating_attention"} {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			layers := []cache.Cache{cache.NewRecurrentCache(4, 32, 2, 4, 8)}
			if name == "hybrid_with_rotating_attention" {
				layers = append(layers, cache.NewKVCache(), cache.NewRotatingKVCache(4))
			}
			pc := newPrefixCache(layers)
			defer pc.close()
			s := pc.begin(seq(1, periodicEnd+5), nil)
			s.scheduleGenerationSnapshots()
			if len(s.pendingSnapshots) != 2 || s.pendingSnapshots[0].offset != periodicEnd ||
				s.pendingSnapshots[0].periodic != periodicCaptureNone {
				t.Fatal("the periodic offset should still be scheduled as an ordinary checkpoint")
			}
		})
	}
}
