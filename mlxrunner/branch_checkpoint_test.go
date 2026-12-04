package mlxrunner

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// closeCheckpointCache releases the trie and live fake caches when the test ends.
func closeCheckpointCache(t *testing.T, pc *prefixCache) *prefixCache {
	t.Helper()
	t.Cleanup(pc.close)
	return pc
}

// useFakeCheckpointCaches classifies the test caches and restores the
// predicates after the test. Synchronize after closing the fixture so later
// allocator accounting tests start from settled state.
func useFakeCheckpointCaches(t *testing.T) {
	t.Helper()
	// These tests drive session.close(), which enters MLX scopes and evals;
	// leave the allocator settled for later memory-accounting tests.
	mlxtest.SkipIfUnavailable(t)
	t.Cleanup(func() {
		mlxtest.Run(t, func(*mlxtest.T) {
			mlx.DefaultStream().Synchronize()
			mlx.ClearCache()
		})
	})
	oldKind, oldMerge, oldShares := checkpointLayerKind, checkpointCopyFreeMerge, checkpointSharesBacking
	checkpointLayerKind = func(c cache.Cache) (attentionKV, recurrent, rotating bool) {
		switch c.(type) {
		case *fakeRewindableCache, *copyIncompatibleKV:
			return true, false, false
		case *fakeRecurrentCache:
			return false, true, false
		case *fakeSlidingWindowCache:
			return false, false, true
		default:
			return oldKind(c)
		}
	}
	checkpointCopyFreeMerge = func(_ cache.Cache, _, child cache.Snapshot) bool { return child != nil }
	t.Cleanup(func() {
		checkpointLayerKind, checkpointCopyFreeMerge, checkpointSharesBacking = oldKind, oldMerge, oldShares
	})
}

func seq(from, to int32) []int32 {
	var out []int32
	for i := from; i <= to; i++ {
		out = append(out, i)
	}
	return out
}

func pendingHistoryBytes(caches []*prefixCache) int64 {
	var bytes int64
	for _, c := range caches {
		walkNodes(c.root, func(n *trieNode) bool {
			for _, snap := range n.snapshots {
				if snap != nil {
					bytes += int64(cache.PendingCopyBytes(snap))
				}
			}
			return true
		})
	}
	return bytes
}

func protectedCheckpoints(pc *prefixCache) []*trieNode {
	var out []*trieNode
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.protected {
			out = append(out, n)
		}
		return true
	})
	return out
}

// rootChildStartingWith returns the root child whose edge starts with token.
func rootChildStartingWith(t *testing.T, pc *prefixCache, token int32) *trieNode {
	t.Helper()
	for _, child := range pc.root.children {
		if child.tokens[0] == trieKey(token) {
			return child
		}
	}
	t.Fatalf("no root child starting with %d", token)
	return nil
}

// removeRecurrentSnapshot drops the recurrent row (layer 1 of newRecurrentEnv), the
// state a rewind that freed the live recurrent cache leaves behind.
func removeRecurrentSnapshot(pc *prefixCache, n *trieNode) {
	snaps := slices.Clone(n.snapshots)
	snaps[1] = nil
	old := n.swapSnapshots(snaps, &pc.pagedOutBytes)
	if old[1] != nil {
		old[1].Close()
	}
}

// buildBranchCheckpoint runs the observed sequence: A is saved, an unrelated request
// moves the live path, A's recurrent row is lost, then B extends A. B's begin
// schedules a branch-point capture at A's end (10) and B's close compacts.
// Returns A's trie node.
func buildBranchCheckpoint(t *testing.T, pc *prefixCache) *trieNode {
	t.Helper()
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	simulateRequest(t, pc, seq(50, 55), []int32{60})
	a := rootChildStartingWith(t, pc, 1)
	removeRecurrentSnapshot(pc, a)
	b := append(seq(1, 10), seq(31, 35)...)
	simulateRequest(t, pc, b, []int32{200, 201})
	return a
}

// lookup returns how many tokens a request restores.
func lookupCheckpointPrefix(pc *prefixCache, inputs []int32) int {
	s := pc.begin(inputs, nil)
	return len(inputs) - len(s.remaining)
}

var branchDivergence = append(append(seq(1, 10), 31, 32, 33), 77, 78)

func TestBranchCheckpointSurvivesCompactionAndRestores(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	a := buildBranchCheckpoint(t, pc)
	if !a.protected || a.endOffset != 10 || len(a.children) != 1 {
		t.Fatalf("branch node protected=%v end=%d children=%d", a.protected, a.endOffset, len(a.children))
	}
	if n := len(protectedCheckpoints(pc)); n != 1 {
		t.Fatalf("protected nodes = %d, want 1", n)
	}
	if got := lookupCheckpointPrefix(pc, branchDivergence); got != 10 {
		t.Fatalf("restored %d, want 10 (the protected checkpoint)", got)
	}
	for i, c := range pc.caches {
		if c.Offset() != 10 {
			t.Fatalf("layer %d offset %d, want 10", i, c.Offset())
		}
	}
}

func TestBranchCheckpointProtectedNodeStillEvictableUnderPressure(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	a := buildBranchCheckpoint(t, pc)
	if !a.protected {
		t.Fatal("setup: branch node not protected")
	}
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.hasSnapshots() {
			snaps := make([]cache.Snapshot, len(n.snapshots))
			for i, s := range n.snapshots {
				if s != nil {
					snaps[i] = &fakeSnapshot{byteSize: 1 << 20}
				}
			}
			n.setSnapshots(snaps, &pc.pagedOutBytes)
		}
		return true
	})
	pc.limitBytes = 1
	pc.enforceEvictionPolicy()
	if n := len(protectedCheckpoints(pc)); n != 0 {
		t.Fatalf("protected nodes after pressure = %d, want 0", n)
	}
	if nodeExistsAtOffset(pc.root, 10) {
		t.Fatal("protected checkpoint survived pressure eviction")
	}
	checkTrieInvariants(t, pc.root)
}

func TestBranchCheckpointSecondChildDoesNotMakeNodeUnevictable(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	a := buildBranchCheckpoint(t, pc)
	// A sibling diverging at the protected node makes it a real branch point.
	simulateRequest(t, pc, append(seq(1, 10), seq(90, 95)...), []int32{1})
	if len(a.children) != 2 || !a.protected {
		t.Fatalf("children=%d protected=%v, want 2 and true", len(a.children), a.protected)
	}
	pc.enforceEvictionPolicy() // within budget: nothing happens
	if len(a.children) != 2 || len(protectedCheckpoints(pc)) != 1 {
		t.Fatal("branch point must stay while under budget")
	}
	// Drain the older child: the node is unary again and must be evictable.
	var old *trieNode
	for _, ch := range a.children {
		if ch.tokens[0] == 31 {
			old = ch
		}
	}
	if old == nil {
		t.Fatal("older child not found")
	}
	pc.evictNode(old)
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.hasSnapshots() {
			snaps := make([]cache.Snapshot, len(n.snapshots))
			for i, s := range n.snapshots {
				if s != nil {
					snaps[i] = &fakeSnapshot{byteSize: 1 << 20}
				}
			}
			n.setSnapshots(snaps, &pc.pagedOutBytes)
		}
		return true
	})
	pc.limitBytes = 1
	pc.enforceEvictionPolicy()
	if n := len(protectedCheckpoints(pc)); n != 0 {
		t.Fatalf("protected nodes after drain+pressure = %d, want 0", n)
	}
	checkTrieInvariants(t, pc.root)
}

func TestBranchCheckpointRotationKeepsSingleProtectedNode(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	a := buildBranchCheckpoint(t, pc)
	var c *trieNode
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.parent == a {
			c = n
		}
		return true
	})
	if c == nil || !hasAllSnapshots(c, pc.caches) {
		t.Fatal("setup: child checkpoint missing")
	}
	pc.protectCheckpoint(c)
	got := protectedCheckpoints(pc)
	if len(got) != 1 {
		t.Fatalf("protected nodes = %d, want 1", len(got))
	}
	if got[0].endOffset != 16 {
		t.Fatalf("protected end = %d, want 16 (newest)", got[0].endOffset)
	}
	checkTrieInvariants(t, pc.root)
}

func TestBranchCheckpointDeclinesOversizedRow(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	a := rootChildStartingWith(t, pc, 1)
	snaps := slices.Clone(a.snapshots)
	snaps[1] = &fakeSnapshot{byteSize: int(maxBranchCheckpointBytes) + 1}
	a.swapSnapshots(snaps, &pc.pagedOutBytes)[1].Close()
	pc.protectCheckpoint(a)
	if a.protected {
		t.Fatal("oversized row was protected")
	}
}

func TestBranchCheckpointRotatingLayersDoNotQualify(t *testing.T) {
	useFakeCheckpointCaches(t)
	tr := &snapshotTracker{}
	caches := []cache.Cache{&fakeRewindableCache{tracker: tr}, &fakeRecurrentCache{tracker: tr}, &fakeSlidingWindowCache{maxSize: 64, tracker: tr}}
	pc := closeCheckpointCache(t, &prefixCache{caches: caches})
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	a := rootChildStartingWith(t, pc, 1)
	pc.protectCheckpoint(a)
	if a.protected {
		t.Fatal("node with rotating layer was protected")
	}
	// A cache without a recurrent layer never qualifies either.
	plain := closeCheckpointCache(t, newTransformerEnv().pc)
	simulateRequest(t, plain, seq(1, 10), []int32{100})
	n := rootChildStartingWith(t, plain, 1)
	plain.protectCheckpoint(n)
	if n.protected {
		t.Fatal("node without a recurrent layer was protected")
	}
}

// The scheduler skips session.close() and rewinds to the root when speculative
// verification fails, so uncommitted state is never attached or protected.
func TestBranchCheckpointFailedVerificationNeverPublishes(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	simulateRequest(t, pc, seq(50, 55), []int32{60})
	removeRecurrentSnapshot(pc, rootChildStartingWith(t, pc, 1))

	inputs := append(seq(1, 10), seq(31, 35)...)
	session := pc.begin(inputs, nil)
	if len(session.pendingSnapshots) != 1 || !session.pendingSnapshots[0].branch {
		t.Fatalf("pending = %+v, want one branch candidate", session.pendingSnapshots)
	}
	session.schedulePrefillSnapshots(nil)
	feedAll(pc.caches, inputs[pc.minCacheOffset():len(inputs)-1])
	// failedVerification path (scheduler.go): no close, just the rewind.
	pc.switchToPath([]*trieNode{pc.root}, 0)
	if n := len(protectedCheckpoints(pc)); n != 0 {
		t.Fatalf("protected nodes after failed verification = %d, want 0", n)
	}
}

func TestBranchCheckpointScoringSessionsAreNotMarked(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newRecurrentEnv().pc)
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	simulateRequest(t, pc, seq(50, 55), []int32{60})
	removeRecurrentSnapshot(pc, rootChildStartingWith(t, pc, 1))
	inputs := append(seq(1, 10), seq(31, 35)...)
	session := pc.beginScore(inputs, nil)
	if len(session.pendingSnapshots) != 1 || session.pendingSnapshots[0].branch {
		t.Fatalf("scoring pending = %+v, want one ordinary capture", session.pendingSnapshots)
	}
	session.schedulePrefillSnapshots(nil)
	feedAll(pc.caches, session.remaining)
	session.attachPrefillSnapshots()
	if !nodeExistsAtOffset(pc.root, 10) || len(protectedCheckpoints(pc)) != 0 {
		t.Fatal("scoring should attach the branch snapshot without marking it")
	}
	session.close()
	if nodeExistsAtOffset(pc.root, 10) {
		t.Fatal("ordinary scoring branch checkpoint survived unary compaction")
	}
}

// newCheckpointTestEnv is newRecurrentEnv with nonzero recurrent row sizes, closed at cleanup.
func newCheckpointTestEnv(t *testing.T, rowSize int) *testEnv {
	t.Helper()
	env := newRecurrentEnv()
	env.caches[1].(*fakeRecurrentCache).rowSize = rowSize
	closeCheckpointCache(t, env.pc)
	return env
}

func newGuardedBranchCheckpoint(t *testing.T) (*prefixCache, *trieNode) {
	t.Helper()
	useFakeCheckpointCaches(t)
	pc := newCheckpointTestEnv(t, 1<<20).pc
	checkpoint := buildCheckpointChain(pc, seq(1, 16), []int{10, 16})[0]
	pc.protectCheckpoint(checkpoint)
	if !pc.guardsCheckpoint(checkpoint) {
		t.Fatal("fixture requires a guarded interior checkpoint")
	}
	return pc, checkpoint
}

func TestStaticSnapshotLimitEvictsGuardedBranchCheckpoint(t *testing.T) {
	pc, checkpoint := newGuardedBranchCheckpoint(t)
	branchEnd := checkpoint.endOffset
	pc.limitBytes = checkpoint.snapshotBytes()
	pc.enforceEvictionPolicy()
	if checkpoint.protected || nodeExistsAtOffset(pc.root, branchEnd) || pc.pagedOutBytes != pc.limitBytes {
		t.Fatal("static snapshot limit did not evict the guarded checkpoint")
	}
}

func TestPeerLookupConsumesDonorCheckpointGuard(t *testing.T) {
	donor, checkpoint := newGuardedBranchCheckpoint(t)
	destination := closeCheckpointCache(t, newRecurrentEnv().pc)
	branchEnd := checkpoint.endOffset
	incoming := append(seq(1, int32(branchEnd)), 99, 100)
	session := destination.begin(incoming, nil, donor)
	defer session.close()
	if got := len(incoming) - len(session.remaining); got != branchEnd {
		t.Fatalf("peer lookup restored %d tokens, want %d from the donor", got, branchEnd)
	}
	if donor.guardCheckpointUntilLookup || !checkpoint.protected {
		t.Fatal("peer lookup should consume the donor's guard and leave its marker in place")
	}
}

func TestUnrelatedLookupConsumesCheckpointGuard(t *testing.T) {
	pc, checkpoint := newGuardedBranchCheckpoint(t)
	branchEnd := checkpoint.endOffset
	terminal := pc.activePath[len(pc.activePath)-1].endOffset
	if got := lookupCheckpointPrefix(pc, []int32{99, 100}); got != 0 {
		t.Fatalf("unrelated lookup unexpectedly restored %d tokens", got)
	}
	// Restore the active path without another lookup so only the miss can consume the guard.
	path, end := findBestMatch(pc.root, pc.key(effectiveKeyTokens(seq(1, int32(terminal)), nil)))
	pc.switchToPath(path, end)
	if pc.minCacheOffset() != terminal || !checkpoint.protected {
		t.Fatal("fixture did not restore the original path and marker")
	}
	if !evictColdHistory([]*prefixCache{pc}, nil, map[*trieNode]int{}, true) || nodeExistsAtOffset(pc.root, branchEnd) {
		t.Fatal("unrelated lookup did not make the checkpoint reclaimable")
	}
}

// countRecurrentSnapshots counts nodes holding a recurrent row (layer 1).
func countRecurrentSnapshots(pc *prefixCache) int {
	rows := 0
	walkNodes(pc.root, func(n *trieNode) bool {
		if len(n.snapshots) > 1 && n.snapshots[1] != nil {
			rows++
		}
		return true
	})
	return rows
}

// checkCheckpointAccounting asserts pagedOutBytes equals the trie's snapshot bytes.
func checkCheckpointAccounting(t *testing.T, pc *prefixCache) {
	t.Helper()
	if sum := checkpointTrieBytes(pc); sum != pc.pagedOutBytes {
		t.Fatalf("pagedOutBytes=%d, trie holds %d", pc.pagedOutBytes, sum)
	}
}

// A copy-requiring retirement sheds the old row. The old KV edge
// remains separate from the newly protected checkpoint during compaction.
func TestBranchCheckpointRotationShedsWhenRetirementWouldCopy(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	kv := a.snapshots[0]
	rows, paged := countRecurrentSnapshots(pc), pc.pagedOutBytes
	pc.protectCheckpoint(c)
	if a.protected || !c.protected || len(protectedCheckpoints(pc)) != 1 {
		t.Fatalf("rotation: a=%v c=%v", a.protected, c.protected)
	}
	if a.snapshots[1] != nil || a.snapshots[0] != kv || a.endOffset != 10 {
		t.Fatal("shed must drop only the old recurrent row and keep its KV handle")
	}
	if countRecurrentSnapshots(pc) != rows-1 || pc.pagedOutBytes != paged-100 {
		t.Fatalf("rows %d->%d paged %d->%d", rows, countRecurrentSnapshots(pc), paged, pc.pagedOutBytes)
	}
	pc.compactPath() // as attachPrefillSnapshots does right after protectCheckpoint
	if c.parent != a || !c.protected {
		t.Fatal("compaction copy-merged the residue into the protected child")
	}
	// The surviving KV materializing later is charged exactly once.
	paged = pc.pagedOutBytes
	kv.(*fakeSnapshot).materialize(50)
	if pc.pagedOutBytes != paged+50 {
		t.Fatalf("materialize charged %d, want 50", pc.pagedOutBytes-paged)
	}
	checkCheckpointAccounting(t, pc)
	checkSnapshotLeaks(t, env.tracker, pc.root)
}

// Rotation is still refused when the old protected node is the live frontier.
func TestBranchCheckpointRotationRefusedAtFrontier(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	pc.activePath = pc.activePath[:2] // a is the live frontier
	pc.protectCheckpoint(c)
	if !a.protected || c.protected || a.snapshots[1] == nil {
		t.Fatal("frontier predecessor must keep its marker and row")
	}
}

func TestBranchCheckpointSuccessiveRotationsKeepOneRetainedRow(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)

	// Rotation 1: the newer checkpoint is a's child; retiring a absorbs it.
	rows, paged := countRecurrentSnapshots(pc), pc.pagedOutBytes
	pc.protectCheckpoint(a.children[0])
	if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != a || a.endOffset != 16 {
		t.Fatalf("rotation 1: protected=%d end=%d", len(got), a.endOffset)
	}
	if countRecurrentSnapshots(pc) != rows-1 || pc.pagedOutBytes != paged-100 {
		t.Fatalf("rotation 1: rows %d->%d paged %d->%d", rows, countRecurrentSnapshots(pc), paged, pc.pagedOutBytes)
	}
	checkCheckpointAccounting(t, pc)

	// Rotation 2: the next turn extends the protected node; close-time
	// compaction must not absorb the new child into the protected parent.
	next := append(append(append(seq(1, 10), seq(31, 35)...), 200, 201), seq(41, 44)...)
	simulateRequest(t, pc, next, []int32{300})
	if len(a.children) != 1 || !a.protected {
		t.Fatalf("protected parent compacted: children=%d", len(a.children))
	}
	rows, paged = countRecurrentSnapshots(pc), pc.pagedOutBytes
	pc.protectCheckpoint(a.children[0])
	if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != a || a.endOffset != 21 {
		t.Fatalf("rotation 2: protected=%d end=%d", len(got), a.endOffset)
	}
	if countRecurrentSnapshots(pc) != rows-1 || pc.pagedOutBytes != paged-100 || !hasAllSnapshots(a, pc.caches) {
		t.Fatalf("rotation 2: rows %d->%d paged %d->%d", rows, countRecurrentSnapshots(pc), paged, pc.pagedOutBytes)
	}
	checkCheckpointAccounting(t, pc)

	// Rotation 3: the retirement merge would copy, so the old row
	// is shed instead; still exactly one row leaves and one marker remains.
	next = append(append(slices.Clone(next), 300), seq(51, 54)...)
	simulateRequest(t, pc, next, []int32{400})
	d := a.children[0]
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	rows, paged = countRecurrentSnapshots(pc), pc.pagedOutBytes
	pc.protectCheckpoint(d)
	if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != d || a.snapshots[1] != nil {
		t.Fatalf("rotation 3: protected=%d shed=%v", len(got), a.snapshots[1] == nil)
	}
	if countRecurrentSnapshots(pc) != rows-1 || pc.pagedOutBytes != paged-100 {
		t.Fatalf("rotation 3: rows %d->%d paged %d->%d", rows, countRecurrentSnapshots(pc), paged, pc.pagedOutBytes)
	}
	checkCheckpointAccounting(t, pc)
	checkTrieInvariants(t, pc.root)
	checkSnapshotLeaks(t, env.tracker, pc.root)
}

func TestBranchCheckpointSplitInsideProtectedEdge(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := newCheckpointTestEnv(t, 100).pc
	a := buildBranchCheckpoint(t, pc)
	row := a.snapshots[1]
	parent := splitNode(a, 4, pc.caches, &pc.pagedOutBytes)
	if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != a || parent.protected {
		t.Fatal("marker must stay on the node that keeps the row")
	}
	if a.endOffset != 10 || a.snapshots[1] != row {
		t.Fatalf("protected end=%d row changed=%v", a.endOffset, a.snapshots[1] != row)
	}
	checkCheckpointAccounting(t, pc)
	if got := lookupCheckpointPrefix(pc, branchDivergence); got != 10 {
		t.Fatalf("restored %d after split, want 10", got)
	}
}

func TestBranchCheckpointParentEvictionMovesMarker(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := newCheckpointTestEnv(t, 100).pc
	a := buildBranchCheckpoint(t, pc)
	row := a.snapshots[1]
	parent := splitNode(a, 4, pc.caches, &pc.pagedOutBytes)
	pc.evictNode(parent) // unprotected parent absorbs the protected child
	if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != parent {
		t.Fatal("marker did not move to the surviving node")
	}
	if parent.endOffset != 10 || parent.snapshots[1] != row {
		t.Fatalf("survivor end=%d row moved=%v", parent.endOffset, parent.snapshots[1] == row)
	}
	checkCheckpointAccounting(t, pc)
}

// Reclaim through the cold-history selector across several trie topologies.
func TestBranchCheckpointReclaimThroughVictimSelection(t *testing.T) {
	evictUntilReleased := func(t *testing.T, pc *prefixCache, a *trieNode, preferred map[*trieNode]int) {
		t.Helper()
		for i := 0; i < 10 && a.protected; i++ {
			if !evictColdHistory([]*prefixCache{pc}, nil, preferred, false) {
				break
			}
		}
		if a.protected || a.parent == nil {
			t.Fatalf("protected node not reclaimed (protected=%v detached=%v)", a.protected, a.parent == nil)
		}
	}
	assertShed := func(t *testing.T, env *testEnv, a *trieNode) {
		t.Helper()
		if a.snapshots[1] != nil || a.snapshots[0] == nil {
			t.Fatal("shed must drop only the recurrent row and keep KV history")
		}
		checkCheckpointAccounting(t, env.pc)
		checkSnapshotLeaks(t, env.tracker, env.pc.root)
	}

	t.Run("unary_copy_requiring_merge", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCheckpointTestEnv(t, 100)
		a := buildBranchCheckpoint(t, env.pc)
		checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
		evictUntilReleased(t, env.pc, a, nil)
		assertShed(t, env, a)
	})
	t.Run("two_children", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCheckpointTestEnv(t, 100)
		a := buildBranchCheckpoint(t, env.pc)
		simulateRequest(t, env.pc, append(seq(1, 10), seq(90, 95)...), []int32{1})
		preferred := map[*trieNode]int{}
		walkNodes(env.pc.root, func(n *trieNode) bool {
			if n != a {
				preferred[n] = 1
			}
			return true
		})
		if !evictColdHistory([]*prefixCache{env.pc}, nil, preferred, false) || a.protected || len(a.children) != 2 {
			t.Fatalf("two-child protected node not reclaimed: protected=%v children=%d", a.protected, len(a.children))
		}
		assertShed(t, env, a)
	})
	t.Run("split_child_without_recurrent_row", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCheckpointTestEnv(t, 100)
		a := buildBranchCheckpoint(t, env.pc)
		splitNode(a.children[0], 3, env.pc.caches, &env.pc.pagedOutBytes)
		evictUntilReleased(t, env.pc, a, nil)
		assertShed(t, env, a)
	})
	t.Run("ordinary_history_first", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCheckpointTestEnv(t, 100)
		a := buildBranchCheckpoint(t, env.pc)
		a.lastUsed = time.Unix(0, 0) // oldest, yet protected
		if _, victim, _ := oldestColdHistory([]*prefixCache{env.pc}, nil, nil, false); victim == nil || victim == a {
			t.Fatal("protected node chosen ahead of equivalent ordinary history")
		}
	})
}

func TestOldestColdHistoryTieBreaks(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tokens []trieKey
		bytes  int
	}{
		{name: "end_offset", tokens: []trieKey{3, 4, 5}, bytes: 1},
		{name: "snapshot_bytes", tokens: []trieKey{3, 4}, bytes: 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pc := closeCheckpointCache(t, newTransformerEnv().pc)
			pc.ensureRoot()
			// Both leaves are ordinary, inherit the same lastUsed, and sit
			// off the active path, where soft pressure can select them.
			first := pc.root.appendChild([]trieKey{1, 2}, 2)
			first.setSnapshots([]cache.Snapshot{&fakeSnapshot{byteSize: 2}}, &pc.pagedOutBytes)
			want := pc.root.appendChild(tc.tokens, len(tc.tokens))
			want.setSnapshots([]cache.Snapshot{&fakeSnapshot{byteSize: tc.bytes}}, &pc.pagedOutBytes)
			pc.advancePath(pc.root, []trieKey{6}, 1)

			if owner, victim, frontier := oldestColdHistory([]*prefixCache{pc}, nil, nil, true); owner != pc || victim != want || frontier {
				t.Fatalf("victim = %p, want %p", victim, want)
			}
		})
	}
}

// Failed verification after the settled-prefill attach: the committed branch
// checkpoint stays valid, speculative tokens never reach the trie.
func TestBranchCheckpointFailedVerificationAfterSettledAttach(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	simulateRequest(t, pc, seq(50, 55), []int32{60})
	removeRecurrentSnapshot(pc, rootChildStartingWith(t, pc, 1))

	inputs := append(seq(1, 10), seq(31, 35)...)
	session := pc.begin(inputs, nil)
	session.schedulePrefillSnapshots(nil)
	feedAll(pc.caches, inputs[pc.minCacheOffset():len(inputs)-1])
	session.attachPrefillSnapshots() // pipeline.go seed(): settle then attach
	feedAll(pc.caches, inputs[len(inputs)-1:])
	feedAll(pc.caches, []int32{500, 501}) // speculative, then rejected
	pc.switchToPath([]*trieNode{pc.root}, 0)

	if got := protectedCheckpoints(pc); len(got) != 1 || got[0].endOffset != 10 {
		t.Fatalf("committed checkpoint lost: %d protected", len(got))
	}
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.endOffset > 10 {
			t.Fatalf("uncommitted tokens reachable: node ends at %d", n.endOffset)
		}
		return true
	})
	if got := lookupCheckpointPrefix(pc, branchDivergence); got != 10 {
		t.Fatalf("restored %d, want 10", got)
	}
	env.assertAllTokens(t, "committed prefix", seq(1, 10))
}

// An ineligible replacement row clears the marker at the same endpoint.
func TestBranchCheckpointRevalidatesReplacementRows(t *testing.T) {
	for _, tc := range []struct {
		name   string
		size   int
		shared bool
	}{
		{"shared_backing", 100, true},
		{"oversized", int(maxBranchCheckpointBytes) + 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			useFakeCheckpointCaches(t)
			env := newCheckpointTestEnv(t, 100)
			pc := env.pc
			a := buildBranchCheckpoint(t, pc)
			if !a.protected {
				t.Fatal("setup: branch node not protected")
			}
			replacement := &fakeSnapshot{tokens: seq(1, 10), to: 10, byteSize: tc.size}
			env.tracker.track(replacement)
			if tc.shared {
				checkpointSharesBacking = func(s cache.Snapshot) bool { return s == replacement }
			}
			// The endpoint loses its row, then a capture at the same end
			// offset fills the layer again.
			removeRecurrentSnapshot(pc, a)
			s := &cacheSession{cache: pc, caches: pc.caches}
			s.attachCapturedSnapshots(a, []cache.Snapshot{nil, replacement})
			if a.protected || a.endOffset != 10 || a.snapshots[1] != replacement {
				t.Fatalf("attach: protected=%v end=%d replaced=%v", a.protected, a.endOffset, a.snapshots[1] == replacement)
			}
			// The already-marked early path of protectCheckpoint revalidates too.
			a.protected = true
			pc.protectCheckpoint(a)
			if a.protected {
				t.Fatal("protectCheckpoint kept the marker on an unqualified row")
			}
			checkCheckpointAccounting(t, pc)
			checkSnapshotLeaks(t, env.tracker, pc.root)
		})
	}
}

// After shedding, leaf removal reclaims the remaining KV history once the
// subtree drains.
func TestBranchCheckpointShedNodeKVStaysReclaimable(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	for i := 0; i < 10 && a.protected; i++ {
		if !evictColdHistory([]*prefixCache{pc}, nil, nil, false) {
			break
		}
	}
	if a.protected || a.snapshots[1] != nil || a.snapshots[0] == nil {
		t.Fatal("setup: protected node was not shed to KV-only")
	}
	// The next unrelated request moves the live frontier away.
	simulateRequest(t, pc, seq(70, 75), []int32{80})
	for i := 0; i < 10 && a.parent != nil; i++ {
		if !evictColdHistory([]*prefixCache{pc}, nil, nil, true) {
			break
		}
	}
	if a.parent != nil {
		t.Fatal("shed node's KV history is unreachable by the retention selector")
	}
	checkCheckpointAccounting(t, pc)
	checkSnapshotLeaks(t, env.tracker, pc.root)
}

// The unrelated request moves the marker before the coincident user and
// branch capture. The user checkpoint must leave that marker in place.
func TestBranchCheckpointCoincidentUserCaptureKeepsMarker(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	removeRecurrentSnapshot(pc, c)
	simulateRequest(t, pc, seq(50, 55), []int32{60})

	// c's edge ends at 16: B's 15 inputs plus its first output.
	next := append(append(append(seq(1, 10), seq(31, 35)...), 200), seq(61, 64)...)
	simulateRequest(t, pc, next, []int32{90}, 16) // user offset == branch offset

	got := protectedCheckpoints(pc)
	if len(got) != 1 || got[0].user || got[0].endOffset == 16 {
		desc := ""
		for _, n := range got {
			desc += fmt.Sprintf(" [%d,%d) user=%v children=%d", n.startOffset(), n.endOffset, n.user, len(n.children))
		}
		t.Fatalf("want exactly one non-user marker off the coincident offset, got %d:%s", len(got), desc)
	}
	var at16 *trieNode
	walkNodes(pc.root, func(n *trieNode) bool {
		if n.endOffset == 16 && n.parent != nil {
			at16 = n
		}
		return true
	})
	if at16 == nil || !at16.user || at16.protected || at16.snapshots[1] == nil {
		t.Fatalf("coincident node at 16: %+v", at16 != nil)
	}
	// A marked node that becomes a user node drops the redundant marker.
	m := got[0]
	m.user = true
	pc.revalidateCheckpoint(m)
	if m.protected {
		t.Fatal("marker kept on a user node")
	}
}

func checkpointTrieBytes(pc *prefixCache) int64 {
	var sum int64
	walkNodes(pc.root, func(n *trieNode) bool { sum += n.snapshotBytes(); return true })
	return sum
}

// feedNativeCheckpoint advances a real KV and recurrent cache by tokens and evaluates
// their state, as a forward pass would. Sizes are 256-byte arrays: KV keys and
// values (1,2,n,8) f32 per 4 tokens, conv (1,4,32) f16, delta (1,2,4,8) f32.
func feedNativeCheckpoint(kv *cache.KVCache, rec *cache.RecurrentCache, tokens []int32) {
	mlx.Scoped(func() {
		n := len(tokens)
		b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, n), SeqQueryLens: []int32{int32(n)}}
		values := make([]float32, 2*n*8)
		for i := range values {
			values[i] = float32(tokens[i%n])
		}
		k := mlx.FromValues(values, 1, 2, n, 8)
		kv.Update(b, k, k)
		rec.Get(b, mlx.DTypeFloat16)
		conv := mlx.Zeros(mlx.DTypeFloat16, 1, 4, 32)
		delta := mlx.Zeros(mlx.DTypeFloat32, 1, 2, 4, 8)
		rec.Put(b, []*mlx.Array{conv}, []*mlx.Array{delta})
		mlx.Eval(append(kv.State(), rec.State()...)...)
	})
	mlx.DefaultStream().Synchronize()
}

// nativeCheckpointFixture is a real KV + recurrent trie: four 4-token nodes, each paged out at
// its end. Earlier rows are the sole owners of their buffers once the live
// state moves on; held is a second reference to the row paged out at 12.
type nativeCheckpointFixture struct {
	pc    *prefixCache
	nodes []*trieNode
	held  cache.Snapshot
}

func newNativeCheckpointFixture() *nativeCheckpointFixture {
	kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
	f := &nativeCheckpointFixture{pc: newPrefixCache([]cache.Cache{kv, rec})}
	f.pc.ensureRoot()
	for start := 0; start < 16; start += 4 {
		tokens := []int32{int32(start + 1), int32(start + 2), int32(start + 3), int32(start + 4)}
		feedNativeCheckpoint(kv, rec, tokens)
		frontier := f.pc.activePath[len(f.pc.activePath)-1]
		n := f.pc.advancePath(frontier, f.pc.key(effectiveKeyTokens(tokens, nil)), start+4)
		n.lastUsed = time.Unix(int64(start+1), 0)
		mlx.Scoped(func() { f.pc.pageOut(n) })
		if start == 8 {
			mlx.Scoped(func() { f.held = rec.Snapshot(0) })
		}
		f.nodes = append(f.nodes, n)
	}
	mlx.DefaultStream().Synchronize()
	return f
}

func (f *nativeCheckpointFixture) close() {
	if f.held != nil {
		f.held.Close()
	}
	f.pc.close()
}

// Accounting with real recurrent rows and lazy KV edges through
// admission, rotation, compression feedback and the capacity loop.
func TestBranchCheckpointRealSnapshotAccounting(t *testing.T) {
	mlxtest.RunSubtest(t, "admission_rotation_compression", func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		f := newNativeCheckpointFixture()
		defer f.close()
		pc, n := f.pc, f.nodes
		caches := []*prefixCache{pc}
		row := int64(n[1].snapshots[1].Size())
		if row == 0 {
			t.Fatal("fixture needs a recurrent row")
		}
		// Lazy KV snapshots own nothing; each recurrent row counts once.
		if pc.pagedOutBytes != 4*row || checkpointTrieBytes(pc) != pc.pagedOutBytes {
			t.Fatalf("paged=%d trie=%d row=%d", pc.pagedOutBytes, checkpointTrieBytes(pc), row)
		}
		pending := pendingHistoryBytes(caches)
		if pending == 0 {
			t.Fatal("fixture needs lazy KV history")
		}

		// Admission adds no logical, pending or physical bytes.
		active := int64(mlx.ActiveMemory())
		pc.protectCheckpoint(n[1])
		if !n[1].protected || pc.pagedOutBytes != 4*row || pendingHistoryBytes(caches) != pending || int64(mlx.ActiveMemory()) != active {
			t.Fatalf("admission: protected=%v paged=%d pending=%d active delta=%d",
				n[1].protected, pc.pagedOutBytes, pendingHistoryBytes(caches), int64(mlx.ActiveMemory())-active)
		}

		// Rotation retires n[1] by a copy-free merge: exactly one row leaves,
		// logically and physically; the KV pending bound is unchanged.
		pc.protectCheckpoint(n[2])
		mlx.DefaultStream().Synchronize()
		if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != n[1] || n[1].endOffset != 12 {
			t.Fatalf("rotation: %d protected, end=%d", len(got), n[1].endOffset)
		}
		if pc.pagedOutBytes != 3*row || checkpointTrieBytes(pc) != pc.pagedOutBytes {
			t.Fatalf("rotation: paged=%d want %d", pc.pagedOutBytes, 3*row)
		}
		if freed := active - int64(mlx.ActiveMemory()); freed != row {
			t.Fatalf("rotation released %d physical bytes, want one row %d", freed, row)
		}
		if got := pendingHistoryBytes(caches); got != pending {
			t.Fatalf("rotation pending %d -> %d", pending, got)
		}

		// Compression feedback. The protected row (from offset 12) is also held
		// by f.held, so evicting it frees no physical bytes and must not be
		// credited; reclaim continues to n[0], whose row it owns alone.
		preferred := map[*trieNode]int{n[0]: 1}
		owner, victim, frontier := oldestColdHistory(caches, nil, preferred, false)
		if owner != pc || victim != n[1] || frontier || !victim.protected || victim.startOffset() != 4 {
			t.Fatal("first victim should be the protected interior at offset 4")
		}
		before, paged := int64(mlx.ActiveMemory()), pc.pagedOutBytes
		owner.evictNode(victim)
		mlx.DefaultStream().Synchronize()
		activeAfterFirst, pagedAfterFirst := int64(mlx.ActiveMemory()), pc.pagedOutBytes
		if logical, physical := paged-pagedAfterFirst, before-activeAfterFirst; logical != row || physical != 0 {
			t.Fatalf("first victim released %d logical bytes and %d physical bytes, want %d and 0", logical, physical, row)
		}

		owner, victim, frontier = oldestColdHistory(caches, nil, preferred, false)
		if owner != pc || victim != n[0] || frontier {
			t.Fatal("second victim should be the interior at offset 0")
		}
		owner.evictNode(victim)
		mlx.DefaultStream().Synchronize()
		if logical, physical := pagedAfterFirst-pc.pagedOutBytes, activeAfterFirst-int64(mlx.ActiveMemory()); logical != row || physical != row {
			t.Fatalf("second victim released %d logical bytes and %d physical bytes, want %d of each", logical, physical, row)
		}
	})

	mlxtest.RunSubtest(t, "compression_reclaim_termination", func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		f := newNativeCheckpointFixture()
		defer f.close()
		pc, n := f.pc, f.nodes
		caches := []*prefixCache{pc}
		row := int64(n[1].snapshots[1].Size())
		pc.protectCheckpoint(n[1])
		pc.protectCheckpoint(n[2])
		mlx.DefaultStream().Synchronize()

		preferred := map[*trieNode]int{n[0]: 1}
		latest := n[3].snapshots[1]
		pending := pendingHistoryBytes(caches)
		before, paged := int64(mlx.ActiveMemory()), pc.pagedOutBytes
		credited := reclaimColdHistory(caches, nil, row, preferred, false)
		released := before - int64(mlx.ActiveMemory())
		if credited != released || credited != row || paged-pc.pagedOutBytes != 2*row {
			t.Fatalf("credited=%d physical=%d logical=%d, want %d physical and %d logical",
				credited, released, paged-pc.pagedOutBytes, row, 2*row)
		}
		if n[1].parent != nil || n[3].parent != nil || n[0].endOffset != 16 ||
			len(pc.activePath) != 2 || pc.activePath[1] != n[0] || n[0].snapshots[1] != latest ||
			len(protectedCheckpoints(pc)) != 0 {
			t.Fatal("reclaim should merge both victims and retain the latest recurrent state")
		}
		if checkpointTrieBytes(pc) != pc.pagedOutBytes || pendingHistoryBytes(caches) != pending {
			t.Fatal("compression left accounting inconsistent")
		}
	})

	mlxtest.RunSubtest(t, "capacity_fit_termination", func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		f := newNativeCheckpointFixture()
		defer f.close()
		pc, n := f.pc, f.nodes
		caches := []*prefixCache{pc}
		row := int64(n[1].snapshots[1].Size())
		pc.protectCheckpoint(n[1])
		mlx.DefaultStream().Synchronize()
		pending := pendingHistoryBytes(caches)
		active := int64(mlx.ActiveMemory())

		// Demand one row of physical headroom.
		// n[2]'s row is also held by f.held, so evicting it first frees nothing
		// and must not end the loop. Among the equally preferred n[0] and the
		// protected n[1], ordinary history goes first.
		preferred := map[*trieNode]int{n[0]: 1, n[1]: 1}
		shortfall := -row
		trimHistory(caches, nil, preferred, discover.MemoryHeadroom{FreeMemoryAboveTarget: &shortfall}, int64(mlx.CacheMemory())+row)

		if got := active - int64(mlx.ActiveMemory()); got != row {
			t.Fatalf("released %d physical bytes, want %d", got, row)
		}
		if nodeExistsAtOffset(pc.root, 12) || nodeExistsAtOffset(pc.root, 4) {
			t.Fatal("loop stopped after a zero-physical victim or took the wrong victims")
		}
		if got := protectedCheckpoints(pc); len(got) != 1 || got[0].endOffset != 8 {
			t.Fatalf("protected checkpoint evicted ahead of ordinary history: %d", len(got))
		}
		if pc.pagedOutBytes != 2*row || checkpointTrieBytes(pc) != pc.pagedOutBytes || pendingHistoryBytes(caches) != pending {
			t.Fatalf("paged=%d want %d; pending %d -> %d", pc.pagedOutBytes, 2*row, pending, pendingHistoryBytes(caches))
		}
	})

	mlxtest.RunSubtest(t, "soft_capacity_guard", func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		f := newNativeCheckpointFixture()
		defer f.close()
		pc, n := f.pc, f.nodes
		guardedRow := n[1].snapshots[1]
		row := int64(guardedRow.Size())
		pc.protectCheckpoint(n[1])
		n[2].lastUsed = time.Time{} // Select the shared row first.
		mlx.DefaultStream().Synchronize()
		active := int64(mlx.ActiveMemory())

		// An unrelated arrival prefers no rows. The reserve needs two rows
		// of headroom, but only one ordinary row can free physical memory.
		preferred := map[*trieNode]int{}
		reserve := int64(mlx.CacheMemory()) + 2*row
		trimHistory([]*prefixCache{pc}, nil, preferred, discover.MemoryHeadroom{}, reserve)

		if got := active - int64(mlx.ActiveMemory()); got != row {
			t.Fatalf("soft trim released %d physical bytes, want %d", got, row)
		}
		if nodeExistsAtOffset(pc.root, 12) || nodeExistsAtOffset(pc.root, 4) {
			t.Fatal("soft trim did not remove both ordinary checkpoints")
		}
		if got := protectedCheckpoints(pc); len(got) != 1 || got[0].endOffset != 8 ||
			got[0].snapshots[1] != guardedRow || !pc.guardsCheckpoint(got[0]) {
			t.Fatal("soft trim did not preserve the guarded row at 8")
		}
	})
}

// copyIncompatibleKV is a sliceable KV fake whose handles never merge copy-free; any
// copying Merge fails the test.
type copyIncompatibleKV struct {
	*fakeRewindableCache
	t *testing.T
}

func (c *copyIncompatibleKV) Merge(parent, child cache.Snapshot) cache.Snapshot {
	c.t.Errorf("copying KV merge of copy-incompatible handles")
	return c.fakeRewindableCache.Merge(parent, child)
}

// newCopyIncompatibleCheckpointEnv must be called after useFakeCheckpointCaches.
func newCopyIncompatibleCheckpointEnv(t *testing.T) *testEnv {
	tr := &snapshotTracker{}
	caches := []cache.Cache{&copyIncompatibleKV{&fakeRewindableCache{tracker: tr}, t}, &fakeRecurrentCache{tracker: tr, rowSize: 100}}
	env := &testEnv{pc: &prefixCache{caches: caches}, caches: caches, tracker: tr}
	closeCheckpointCache(t, env.pc)
	checkpointCopyFreeMerge = func(l cache.Cache, _, child cache.Snapshot) bool {
		if _, ok := l.(*copyIncompatibleKV); ok {
			return false
		}
		return child != nil
	}
	return env
}

// runBranchCheckpointTurns runs one turn per offset and returns the cached
// token count for each turn. Each turn extends the shared prefix and adds a
// unique tail. Removing earlier tails leaves a unary predecessor at rotation.
func runBranchCheckpointTurns(t *testing.T, env *testEnv, offs []int, user ...int) []int {
	t.Helper()
	pc := env.pc
	conv := seq(1, int32(offs[len(offs)-1]))
	var cached []int
	for k, end := range offs {
		var prev *trieNode
		var prevKV cache.Snapshot
		if got := protectedCheckpoints(pc); len(got) == 1 {
			prev, prevKV = got[0], got[0].snapshots[0]
			for _, ch := range slices.Clone(prev.children) {
				if len(ch.children) == 0 && !slices.Contains(pc.activePath, ch) {
					pc.evictNode(ch)
				}
			}
		}
		inputs := append(slices.Clone(conv[:end]), seq(int32(100000+100*k), int32(100009+100*k))...)
		r := simulateRequest(t, pc, inputs, []int32{int32(90000 + k)}, user...)
		cached = append(cached, len(inputs)-len(r.remaining))
		if k == 0 {
			continue
		}
		if got := protectedCheckpoints(pc); len(got) != 1 || got[0].endOffset != offs[k-1] {
			t.Fatalf("turn %d: %d protected, want one at %d", k, len(got), offs[k-1])
		}
		if prev != nil && (prev.protected || prev.snapshots[1] != nil || prev.snapshots[0] != prevKV) {
			t.Fatalf("turn %d: old checkpoint at %d not shed row-only with its KV handle", k, prev.endOffset)
		}
		interior := 0
		walkNodes(pc.root, func(n *trieNode) bool {
			if n != pc.root && len(n.children) > 0 && !n.user && len(n.snapshots) > 1 && n.snapshots[1] != nil {
				interior++
			}
			return true
		})
		if interior != 1 {
			t.Fatalf("turn %d: %d interior non-user recurrent rows, want only the protected one", k, interior)
		}
		checkCheckpointAccounting(t, pc)
	}
	return cached
}

func lookupCheckpointAt(pc *prefixCache, conv []int32, k int) int {
	return lookupCheckpointPrefix(pc, append(slices.Clone(conv[:k]), 999999, 999998))
}

// Rotate successive copy-incompatible branch checkpoints without merging KV.
func TestBranchCheckpointCopyIncompatibleRotations(t *testing.T) {
	t.Run("branch_checkpoints_only", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCopyIncompatibleCheckpointEnv(t)
		offs := []int{10, 20, 30}
		cached := runBranchCheckpointTurns(t, env, offs)
		if cached[2] != 10 {
			t.Fatalf("third turn restored %d, want 10", cached[2])
		}
		if got := lookupCheckpointAt(env.pc, seq(1, 30), 30); got != 20 {
			t.Fatalf("next begin restored %d, want 20", got)
		}
		checkSnapshotLeaks(t, env.tracker, env.pc.root)
	})
	// Periodic captures survive rotation. The capture at 16,383 serves longer
	// matches than the branch checkpoint at 14,999.
	t.Run("with_periodic_checkpoints", func(t *testing.T) {
		useFakeCheckpointCaches(t)
		env := newCopyIncompatibleCheckpointEnv(t)
		offs := []int{10505, 14999, 16497}
		cached := runBranchCheckpointTurns(t, env, offs, 8191, 16383)
		if cached[2] != 10505 {
			t.Fatalf("third turn restored %d, want 10505", cached[2])
		}
		conv := seq(1, 16497)
		for _, tc := range []struct{ k, want int }{{15500, 14999}, {16497, 16383}, {9000, 8191}} {
			if got := lookupCheckpointAt(env.pc, conv, tc.k); got != tc.want {
				t.Fatalf("lookup %d restored %d, want %d", tc.k, got, tc.want)
			}
		}
		checkSnapshotLeaks(t, env.tracker, env.pc.root)
	})
}

// buildCheckpointChain builds a linear path ending at ends, each node paged out with a KV
// edge and an exact-end recurrent row.
func buildCheckpointChain(pc *prefixCache, conv []int32, ends []int) []*trieNode {
	pc.ensureRoot()
	var nodes []*trieNode
	start := 0
	for _, end := range ends {
		feedAll(pc.caches, conv[start:end])
		frontier := pc.activePath[len(pc.activePath)-1]
		n := pc.advancePath(frontier, pc.key(effectiveKeyTokens(conv[start:end], nil)), end)
		pc.pageOut(n)
		nodes = append(nodes, n)
		start = end
	}
	return nodes
}

// Removing exact recurrent rows forces a lookup to restore an earlier row.
func TestBranchCheckpointRestoreFallsBackAfterHistoryEviction(t *testing.T) {
	useFakeCheckpointCaches(t)
	const baseEnd, residueEnd, firstEnd, branchEnd, deepEnd, tailEnd = 3, 5, 8, 10, 16, 20
	conv := seq(1, tailEnd)
	pc := newCheckpointTestEnv(t, 100).pc
	nodes := buildCheckpointChain(pc, conv, []int{baseEnd, residueEnd, firstEnd, branchEnd, deepEnd, tailEnd})
	residue, first, branch, deep := nodes[1], nodes[2], nodes[3], nodes[4]
	first.user, deep.user = true, true
	removeRecurrentSnapshot(pc, residue)
	pc.protectCheckpoint(branch)

	// Losing the deeper periodic row still leaves the first row available.
	pc.evictNode(deep)
	if nodeExistsAtOffset(pc.root, deepEnd) {
		t.Fatal("merge must drop the deeper periodic row")
	}
	if got := lookupCheckpointAt(pc, conv, firstEnd+1); got != firstEnd {
		t.Fatalf("before removing the first row, restored %d, want %d", got, firstEnd)
	}
	pc.evictNode(first)
	if nodeExistsAtOffset(pc.root, firstEnd) || !first.protected || first.endOffset != branchEnd {
		t.Fatal("merge must drop the first periodic row and inherit the branch marker")
	}
	if got := lookupCheckpointAt(pc, conv, firstEnd+1); got != baseEnd {
		t.Fatalf("after removing the first row, restored %d, want %d", got, baseEnd)
	}
	pc.evictNode(residue) // Absorb the KV-only edge into the marked checkpoint.
	kv := residue.snapshots[0]
	pc.shedCheckpoint(residue)
	if residue.protected || residue.snapshots[1] != nil || kv == nil || residue.snapshots[0] != kv ||
		residue.startOffset() != baseEnd || residue.endOffset != branchEnd {
		t.Fatal("shedding the branch row must keep KV across the first periodic boundary")
	}
	pc.evictNode(deep) // Remove the merged tail.
	if got := lookupCheckpointAt(pc, conv, branchEnd+1); got != baseEnd {
		t.Fatalf("after removing the tail, restored %d, want %d", got, baseEnd)
	}
	checkCheckpointAccounting(t, pc)
}

// Capture a branch checkpoint during prefill, then trim history before lookup.
// The next lookup restores the checkpoint and consumes its guard.
func TestBranchCheckpointSurvivesTimerRetentionUntilLookup(t *testing.T) {
	const branchEnd, periodicEnd, terminalEnd, lookupMatch = 14999, 16383, 16502, 16497
	for _, tc := range []struct {
		name      string
		idle      bool
		shortfall bool
	}{
		{name: "timer_then_one_lookup"},
		{name: "idle_frontier", idle: true},
		{name: "hard_shortfall", shortfall: true},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			if !mlx.GPUIsAvailable() {
				t.Skip("GPU allocator counters required")
			}
			kv, rec := cache.NewKVCache(), cache.NewRecurrentCache(4, 32, 2, 4, 8)
			pc := newPrefixCache([]cache.Cache{kv, rec})
			defer pc.close()
			conv := seq(1, terminalEnd+1)
			s := pc.begin(conv, nil)
			s.pendingSnapshots = []pendingSnapshot{{offset: branchEnd, branch: true}}
			s.schedulePrefillSnapshots([]int{periodicEnd, terminalEnd})
			start := 0
			for _, end := range []int{branchEnd, periodicEnd, terminalEnd} {
				feedNativeCheckpoint(kv, rec, conv[start:end])
				start = end
			}
			s.attachPrefillSnapshots()
			checkpoints := protectedCheckpoints(pc)
			if len(checkpoints) != 1 || checkpoints[0].endOffset != branchEnd {
				t.Fatal("missing marked branch capture")
			}
			checkpoint := checkpoints[0]
			row := checkpoint.snapshots[1]
			rowBytes := int64(row.Size())
			if rowBytes == 0 || !nodeExistsAtOffset(pc.root, periodicEnd) || !nodeExistsAtOffset(pc.root, terminalEnd) {
				t.Fatal("fixture requires the marked, periodic and terminal captures")
			}
			caches := []*prefixCache{pc}
			var idle []*prefixCache
			if tc.idle {
				idle = caches
			}
			trim := func() {
				memory := discover.MemoryHeadroom{AvailableRAM: idleCopyBytes(idle)}
				// Ask for two rows of headroom so the periodic row alone
				// cannot bring usage down to the target.
				reserve := int64(mlx.CacheMemory()) + 2*rowBytes
				if tc.shortfall {
					mlx.ClearCache()
					immediate := -2 * rowBytes
					memory.FreeMemoryAboveTarget = &immediate
					reserve = 0
				}
				// An unrelated incoming request exercises the branch guard
				// independently of between-request restore points.
				trimHistory(caches, idle, map[*trieNode]int{}, memory, reserve)
			}
			trim()
			if nodeExistsAtOffset(pc.root, periodicEnd) {
				t.Fatalf("timer did not evict the periodic row at %d", periodicEnd)
			}
			if tc.shortfall {
				if nodeExistsAtOffset(pc.root, branchEnd) || checkpoint.protected {
					t.Fatal("reported free-page shortfall did not release the marked row")
				}
				return
			}
			trim()
			if !checkpoint.protected || checkpoint.endOffset != branchEnd || checkpoint.snapshots[1] != row {
				t.Fatalf("timer dropped the guarded row at %d", branchEnd)
			}
			if tc.idle {
				if pc.activePath[len(pc.activePath)-1] != checkpoint || pc.minCacheOffset() != terminalEnd {
					t.Fatal("idle trim did not stop at the marked frontier below the live offset")
				}
				return
			}
			if got := lookupCheckpointAt(pc, conv, lookupMatch); got != branchEnd {
				t.Fatalf("lookup matching %d restored %d, want %d", lookupMatch, got, branchEnd)
			}
			// Make the existing checkpoint interior again without another
			// lookup or capture, so ordinary frontier protection cannot hide
			// whether the one-lookup guard was consumed.
			path, end := findBestMatch(pc.root, pc.key(effectiveKeyTokens(conv[:terminalEnd], nil)))
			pc.switchToPath(path, end)
			if pc.minCacheOffset() != terminalEnd {
				t.Fatal("setup: failed to restore the terminal checkpoint")
			}
			trim()
			if nodeExistsAtOffset(pc.root, branchEnd) || checkpoint.protected {
				t.Fatal("one lookup did not make the interior row reclaimable")
			}
		})
	}
}

// Evicting a KV-only node whose child is protected moves
// the marker to the survivor and repairs the active path.
func TestBranchCheckpointResidueEvictionMovesMarker(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCheckpointTestEnv(t, 100)
	pc := env.pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	pc.protectCheckpoint(c)
	pc.evictNode(a)
	if !a.protected || a.endOffset != 16 || c.parent != nil || slices.Contains(pc.activePath, c) ||
		pc.activePath[len(pc.activePath)-1] != a {
		t.Fatal("survivor must hold the marker at 16 and replace the child on the active path")
	}
	checkCheckpointAccounting(t, pc)
	checkSnapshotLeaks(t, env.tracker, pc.root)
}

// Rotate to a checkpoint on a different branch.
func TestBranchCheckpointCrossBranchRotation(t *testing.T) {
	for _, copyFree := range []bool{true, false} {
		t.Run(fmt.Sprintf("copy_free_%v", copyFree), func(t *testing.T) {
			useFakeCheckpointCaches(t)
			env := newCheckpointTestEnv(t, 100)
			pc := env.pc
			a := buildBranchCheckpoint(t, pc)
			x := rootChildStartingWith(t, pc, 50)
			if !copyFree {
				checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
			}
			rows, paged := countRecurrentSnapshots(pc), pc.pagedOutBytes
			pc.protectCheckpoint(x)
			if got := protectedCheckpoints(pc); len(got) != 1 || got[0] != x {
				t.Fatal("marker must move to the other branch")
			}
			if countRecurrentSnapshots(pc) != rows-1 || pc.pagedOutBytes != paged-100 {
				t.Fatalf("rows %d->%d paged %d->%d", rows, countRecurrentSnapshots(pc), paged, pc.pagedOutBytes)
			}
			if copyFree && a.endOffset != 16 || !copyFree && (a.endOffset != 10 || a.snapshots[1] != nil) {
				t.Fatalf("old node end=%d row=%v", a.endOffset, a.snapshots[1] != nil)
			}
			checkCheckpointAccounting(t, pc)
			checkSnapshotLeaks(t, env.tracker, pc.root)
		})
	}
}

// Compaction keeps a row-bearing parent separate from the protected last
// node while the merge would copy.
func TestBranchCheckpointCompactionGuardOnProtectedLastNode(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := newCheckpointTestEnv(t, 100).pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	parentRow := a.snapshots[1]
	a.protected = false
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	pc.protectCheckpoint(c)
	pc.compactPath()
	if c.parent != a || !c.protected || parentRow == nil || a.snapshots[1] != parentRow {
		t.Fatal("guard must keep the unmarked parent's row and the protected child")
	}
	checkpointCopyFreeMerge = func(_ cache.Cache, _, child cache.Snapshot) bool { return child != nil }
	pc.compactPath()
	if !a.protected || a.endOffset != 16 || len(pc.activePath) != 2 {
		t.Fatal("copy-free compaction must merge and keep the marker on the survivor")
	}
	if parentRow.(*fakeSnapshot).closeCount != 1 {
		t.Fatal("copy-free compaction must release the unmarked parent's row")
	}
}

// Cold reclaim makes progress on a trie with several KV-only predecessors.
func TestBranchCheckpointReclaimOnResidueHeavyTrie(t *testing.T) {
	useFakeCheckpointCaches(t)
	env := newCopyIncompatibleCheckpointEnv(t)
	runBranchCheckpointTurns(t, env, []int{10, 20, 30, 40})
	pc := env.pc
	mlxtest.Run(t, func(*mlxtest.T) { reclaimColdHistory([]*prefixCache{pc}, nil, 1<<40, nil, false) })
	if n := len(protectedCheckpoints(pc)); n != 0 {
		t.Fatalf("protected node not reclaimed: %d", n)
	}
	checkCheckpointAccounting(t, pc)
	checkSnapshotLeaks(t, env.tracker, pc.root)
}

// Under the static limit, copy-requiring unmarked unary nodes
// go after ordinary victims, yet stay evictable.
func TestBranchCheckpointStaticLimitRanksCopyRequiringResidueLast(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := newCheckpointTestEnv(t, 100).pc
	a := buildBranchCheckpoint(t, pc)
	c := a.children[0]
	checkpointCopyFreeMerge = func(cache.Cache, cache.Snapshot, cache.Snapshot) bool { return false }
	pc.protectCheckpoint(c) // a: residue; c: protected frontier
	x := rootChildStartingWith(t, pc, 50)
	a.lastUsed = time.Unix(0, 0)
	if pc.staticEvictionRank(x) != 0 || pc.staticEvictionRank(c) != 1 || pc.staticEvictionRank(a) != 2 {
		t.Fatalf("ranks x=%d c=%d a=%d", pc.staticEvictionRank(x), pc.staticEvictionRank(c), pc.staticEvictionRank(a))
	}
	pc.limitBytes = pc.pagedOutBytes - 1
	pc.enforceEvictionPolicy()
	if x.parent != nil || a.parent == nil || a.endOffset != 10 {
		t.Fatal("the ordinary leaf must go before the older copy-requiring residue")
	}
	pc.limitBytes = 1
	pc.enforceEvictionPolicy()
	if a.endOffset == 10 {
		t.Fatal("the residue must stay evictable when nothing else is left")
	}
}

// KVCache.Free materializes every lazy snapshot, including a
// residue's; the counter is charged exactly the pending bound, once.
func TestBranchCheckpointFreeAllMaterializesResidueKVOnce(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := newNativeCheckpointFixture()
		defer f.close()
		pc, n := f.pc, f.nodes
		caches := []*prefixCache{pc}
		pc.protectCheckpoint(n[1])
		pc.shedCheckpoint(n[1]) // KV-only residue, as after a shed rotation
		pending, before := pendingHistoryBytes(caches), pc.pagedOutBytes
		if pending == 0 {
			t.Fatal("fixture needs lazy KV")
		}
		mlx.Scoped(func() { pc.freeAll() })
		mlx.DefaultStream().Synchronize()
		if got := pc.pagedOutBytes - before; got != pending {
			t.Fatalf("freeAll charged %d, want pending bound %d", got, pending)
		}
		if pendingHistoryBytes(caches) != 0 || checkpointTrieBytes(pc) != pc.pagedOutBytes || n[1].snapshots[0].Size() == 0 {
			t.Fatal("residue KV not materialized exactly once")
		}
	})
}

func TestBranchCheckpointPureKVUsesOrdinaryCompaction(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newTransformerEnv().pc)
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	inputs := append(seq(1, 10), seq(31, 35)...)
	if got := simulateRequest(t, pc, inputs, []int32{200}); len(inputs)-len(got.remaining) != 10 {
		t.Fatalf("extension restored %d, want 10", len(inputs)-len(got.remaining))
	}
	if len(protectedCheckpoints(pc)) != 0 || nodeExistsAtOffset(pc.root, 10) {
		t.Fatal("pure KV generation should compact the old endpoint without marking it")
	}
	if got := lookupCheckpointPrefix(pc, branchDivergence); got != 13 {
		t.Fatalf("divergence restored %d, want all 13 matching tokens", got)
	}
}

func TestBranchCheckpointPureKVStaticLimitVictimOrder(t *testing.T) {
	pc := closeCheckpointCache(t, newTransformerEnv().pc)
	pc.ensureRoot()
	older := pc.advancePath(pc.root, []trieKey{1}, 1)
	frontier := pc.advancePath(older, []trieKey{2}, 2)
	leaf := pc.root.appendChild([]trieKey{3}, 1)
	older.lastUsed = leaf.lastUsed.Add(-time.Second)
	older.setSnapshots([]cache.Snapshot{&fakeSnapshot{byteSize: 1}}, &pc.pagedOutBytes)
	leaf.setSnapshots([]cache.Snapshot{&fakeSnapshot{byteSize: 1}}, &pc.pagedOutBytes)

	// Merging across the missing frontier snapshot discards the older node's
	// snapshot, bringing the cache within its limit in one eviction.
	pc.limitBytes = 1
	pc.enforceEvictionPolicy()
	if frontier.parent != nil || older.endOffset != 2 || leaf.parent != pc.root || pc.pagedOutBytes != pc.limitBytes {
		t.Fatal("static eviction should merge the older unary node and keep the newer leaf")
	}
}

func TestBranchCheckpointRecurrentOnlyUsesOrdinaryCompaction(t *testing.T) {
	useFakeCheckpointCaches(t)
	tracker := &snapshotTracker{}
	pc := closeCheckpointCache(t, newPrefixCache([]cache.Cache{&fakeRecurrentCache{tracker: tracker}}))
	simulateRequest(t, pc, seq(1, 10), []int32{100})
	simulateRequest(t, pc, seq(50, 55), []int32{60})
	branch := rootChildStartingWith(t, pc, 1)
	branch.setSnapshots(nil, &pc.pagedOutBytes)

	inputs := append(seq(1, 10), seq(31, 35)...)
	got := simulateRequest(t, pc, inputs, []int32{200})
	if got.pendingSnapshots != 1 || len(got.remaining) != len(inputs) {
		t.Fatalf("extension scheduled %d captures and restored %d tokens, want 1 and 0", got.pendingSnapshots, len(inputs)-len(got.remaining))
	}
	if len(protectedCheckpoints(pc)) != 0 || branch.endOffset != len(inputs) || len(branch.children) != 0 {
		t.Fatal("recurrent-only generation should compact the captured branch into the terminal endpoint")
	}
	checkSnapshotLeaks(t, tracker, pc.root)
}

func TestBranchCheckpointRecurrentOnlyVictimOrder(t *testing.T) {
	useFakeCheckpointCaches(t)
	pc := closeCheckpointCache(t, newPrefixCache([]cache.Cache{&fakeRecurrentCache{}}))
	pc.ensureRoot()
	older := pc.advancePath(pc.root, []trieKey{1}, 1)
	frontier := pc.advancePath(older, []trieKey{2}, 2)
	oldLeaf := pc.root.appendChild([]trieKey{3}, 1)
	newLeaf := pc.root.appendChild([]trieKey{4}, 1)
	for i, n := range []*trieNode{older, oldLeaf, newLeaf} {
		n.lastUsed = time.Unix(int64(i), 0)
		n.setSnapshots([]cache.Snapshot{&fakeSnapshot{byteSize: 1}}, &pc.pagedOutBytes)
	}
	pc.protectCheckpoint(oldLeaf)

	// The unary node has no child snapshot, so cold eviction starts with the older leaf.
	if _, victim, _ := oldestColdHistory([]*prefixCache{pc}, nil, nil, false); victim != oldLeaf {
		t.Fatal("cold eviction should prefer the older eligible leaf")
	}
	pc.limitBytes = 2
	pc.enforceEvictionPolicy()
	if frontier.parent != nil || older.endOffset != 2 || oldLeaf.parent != pc.root ||
		newLeaf.parent != pc.root || pc.pagedOutBytes != pc.limitBytes {
		t.Fatal("static eviction should merge the oldest unary node and keep both newer leaves")
	}
}
