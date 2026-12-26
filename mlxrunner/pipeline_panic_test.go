package mlxrunner

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

type panicDecoder struct {
	drained bool
}

func (*panicDecoder) next(int) ([]sampler.Result, error) { panic("decode failed") }
func (d *panicDecoder) drain() ([]sampler.Result, int, error) {
	d.drained = true
	panic("second drain")
}
func (*panicDecoder) close() {}

// In #18856, a second drain replaced the original MLX panic.
func TestDecodePreservesPanic(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		d := &panicDecoder{}
		request := request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}}}
		var failure any
		func() {
			defer func() { failure = recover() }()
			_ = driveTestDecoder(context.Background(), &Runner{}, request, &cacheSession{inputs: []int32{1}}, d, 0)
		}()
		if failure != "decode failed" {
			t.Fatalf("panic = %v, want original decode failure", failure)
		}
		if d.drained {
			t.Fatal("decoder drained after a panic")
		}
	})
}

type panicForwardModel struct{ textOnlyModel }

func (panicForwardModel) Forward(_ *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	caches[0].(*fakeRewindableCache).feed([]int32{1, 2, 3})
	panic("forward failed")
}

// In #18856, cache close replaced the original panic with an offset error.
func TestGeneratePreservesPanicWithoutSavingCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := &fakeRewindableCache{tracker: &snapshotTracker{}}
		pc := newPrefixCache([]cache.Cache{kv})
		r := &Runner{Model: panicForwardModel{}, cache: pc}
		var failure any
		func() {
			defer func() { failure = recover() }()
			mlx.Scoped(func() {
				s := &batchScheduler{r: r, slots: []*batchSlot{{cache: pc, targets: pc.caches}}}
				s.admit(request{Ctx: context.Background(), Tokens: []int32{1, 2}})
				s.step()
			})
		}()
		if failure != "forward failed" {
			t.Fatalf("panic = %v, want original forward failure", failure)
		}
		if len(pc.root.children) != 0 {
			t.Fatalf("saved %d cache paths after failed forward", len(pc.root.children))
		}
	})
}

func TestGenerateStillSavesCacheOnSuccess(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := &fakeRewindableCache{tracker: &snapshotTracker{}}
		pc := newPrefixCache([]cache.Cache{kv})
		tok := newTestTokenizer(t, []int32{7})
		r := &Runner{
			Model:     &fakeMTPModel{predict: map[int32]int32{1: 2, 2: 3, 3: 7}, tok: tok},
			Tokenizer: tok,
			Sampler:   sampler.New(4096),
			cache:     pc,
		}
		request := request{
			Ctx:               context.Background(),
			Tokens:            []int32{1, 2},
			Responses:         make(chan CompletionResponse, 4),
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}},
		}
		s := &batchScheduler{r: r, slots: []*batchSlot{{cache: pc, targets: pc.caches}}}
		mlx.Scoped(func() { s.admit(request) })
		for range 10 {
			mlx.Scoped(func() { s.step() })
			if s.slots[0].request == nil {
				break
			}
		}
		if s.slots[0].request != nil {
			t.Fatal("request did not finish")
		}
		_, final := collectResponses(request.Responses)
		if !final.Done || final.EvalCount != 1 {
			t.Fatalf("final response = %+v", final)
		}
		if len(pc.root.children) != 1 {
			t.Fatalf("saved cache paths = %d, want 1", len(pc.root.children))
		}
	})
}

type panicAcceptDraftsModel struct {
	fakeMTPModel
	updateFirstCache bool
	onForward        func()
}

func (m *panicAcceptDraftsModel) NewCaches() []cache.Cache {
	return []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
}

func (m *panicAcceptDraftsModel) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	if m.onForward != nil {
		m.onForward()
	}
	if m.updateFirstCache && len(caches) > 0 {
		if kv, ok := caches[0].(cache.Attention); ok {
			zeros := mlx.Zeros(mlx.DTypeFloat32, b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
			kv.Update(b, zeros, zeros)
		} else if rc, ok := caches[0].(*fakeRewindableCache); ok {
			rc.feed([]int32{1, 2, 3})
		}
	}
	panic("forward failed")
}

type panicCommittedDrafter struct{ nopDrafter }

func (panicCommittedDrafter) committed(*mlx.Array, *mlx.Array, int, []batch.MediaItem) {
	panic("drafter commit failed")
}

type panicBlockDraft struct{ *fakeBlockDraft }

func (d *panicBlockDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	if len(draftCaches) > 0 && b.InputIDs != nil {
		zeros := mlx.Zeros(mlx.DTypeFloat32, b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
		draftCaches[0].(cache.Attention).Update(b, zeros, zeros)
	}
	panic("draft forward failed")
}

type panicBatchBlockDraft struct{ *panicBlockDraft }

func (d *panicBatchBlockDraft) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	if len(rows) > 0 && len(caches) > 0 && len(caches[0]) > 0 {
		d.Forward(rows[0], nil, cache.Layers(caches[0]))
	}
	panic("draft forward failed")
}

type panicBatchScheduleBlockDraft struct {
	*panicBlockDraft
	failRow int
	seen    int
}

func (d *panicBatchScheduleBlockDraft) NewCaches() []cache.Cache {
	d.seen++
	if d.seen-1 == d.failRow {
		// Pre-populated schedule with a captured snapshot forces scheduleSpeculation
		// to panic inside prepareBlock while preserving the pre-existing handle.
		kv := cache.NewKVCache()
		zero := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1)
		kv.PrepareSnapshots([]int{1})
		kv.Update(nil, zero, zero)
		return []cache.Cache{cache.NewKVCache(), kv}
	}
	return []cache.Cache{cache.NewKVCache()}
}

func (d *panicBatchScheduleBlockDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	return d.fakeBlockDraft.Forward(b, nil, draftCaches)
}

func (d *panicBatchScheduleBlockDraft) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	panic("unexpected ForwardBatch after prepare failure")
}

type trackedCloseSnapshot struct {
	cache.Snapshot
	closes     int
	closePanic string
}

func (s *trackedCloseSnapshot) Close() {
	s.closes++
	if s.Snapshot != nil {
		s.Snapshot.Close()
	}
	if s.closePanic != "" {
		panic(s.closePanic)
	}
}

type trackedTestCache struct {
	cache.Cache
	takePanic        string
	takePanicOnce    bool
	takeCalls        int
	closePanicOnTake string
	restorePanic     string
	snaps            []*trackedCloseSnapshot
}

func (c *trackedTestCache) TakeSnapshots() []cache.Snapshot {
	c.takeCalls++
	if c.takePanic != "" && (!c.takePanicOnce || c.takeCalls == 1) {
		panic(c.takePanic)
	}
	raw := c.Cache.TakeSnapshots()
	for i, s := range raw {
		if s == nil {
			continue
		}
		wrapped := &trackedCloseSnapshot{Snapshot: s}
		if i == 0 && c.closePanicOnTake != "" {
			wrapped.closePanic = c.closePanicOnTake
		}
		c.snaps = append(c.snaps, wrapped)
		raw[i] = wrapped
	}
	return raw
}

func (c *trackedTestCache) Restore(s cache.Snapshot, target int) bool {
	if s != nil && c.restorePanic != "" {
		panic(c.restorePanic)
	}
	return c.Cache.Restore(s, target)
}

func (c *trackedTestCache) Batch(owners []cache.Cache) (cache.Layer, error) {
	return &trackedBatchLayer{rows: owners}, nil
}

type trackedBatchLayer struct{ rows []cache.Cache }

func (l *trackedBatchLayer) State() []*mlx.Array {
	var state []*mlx.Array
	for _, r := range l.rows {
		state = append(state, r.State()...)
	}
	return state
}

type collectiveHybridModel struct {
	*collectiveRecurrentModel
}

func (m *collectiveHybridModel) NewCaches() []cache.Cache {
	return append(m.collectiveRecurrentModel.NewCaches(), cache.NewKVCache())
}

func (m *collectiveHybridModel) Forward(b *batch.Batch, layers []cache.Layer) (*mlx.Array, *mlx.Array) {
	out, aux := m.collectiveRecurrentModel.Forward(b, layers[:1])
	kv := b.InputIDs.AsType(mlx.DTypeFloat32).Reshape(b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
	layers[1].(cache.Attention).Update(b, kv, kv)
	return out, aux
}

// Verify panic unwinding in acceptDrafts preserves the original panic even when
// replay is nil, closes captured snapshots without rewinding live offsets, and
// retains no MLX arrays or pending rollbacks.
func TestAcceptDraftsPreservesPanicWithoutReplay(t *testing.T) {
	for _, deferRollbacks := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("deferRollbacks=%v", deferRollbacks), func(t *mlxtest.T) {
			mlx.DefaultStream().Synchronize()
			baseline := mlx.LiveArrays()
			func() {
				tok := newTestTokenizer(t, []int32{7})
				m := &panicAcceptDraftsModel{fakeMTPModel: fakeMTPModel{tok: tok}, updateFirstCache: true}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				cs := m.NewCaches()
				for _, c := range cs {
					defer c.Free()
				}
				r.Sampler.Add(0, sampler.Options{Temperature: 0}, nil)
				var spec *speculationSession
				var failure any
				mlx.Scoped(func() {
					drafts := []int32{2, 3}
					spec = &speculationSession{
						spec:    &speculation{r: r, slotID: 0, targets: cs, deferRollbacks: deferRollbacks},
						drafter: nopDrafter{},
					}
					pos := 0
					defer func() { failure = recover() }()
					r.acceptDrafts([]draftRound{{
						s:          spec,
						position:   &pos,
						current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
						candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(drafts), nil)},
					}}, 0)
				})
				if failure != "forward failed" {
					t.Fatalf("panic = %v, want original forward failure", failure)
				}
				if !spec.failedVerification || spec.pendingRollback != nil {
					t.Fatalf("session state = (%v, %+v), want failedVerification=true, pendingRollback=nil", spec.failedVerification, spec.pendingRollback)
				}
				if got0, got1 := cs[0].Offset(), cs[1].Offset(); got0 != 3 || got1 != 0 {
					t.Fatalf("offsets = (%d, %d), want (3, 0) untouched on panic", got0, got1)
				}
				spec.drainRollback()
				for i, c := range cs {
					if snaps := c.TakeSnapshots(); len(snaps) != 0 {
						t.Fatalf("cache %d retained %d snapshot slots after panic", i, len(snaps))
					}
				}
			}()
			mlx.DefaultStream().Synchronize()
			if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
				t.Fatalf("live MLX arrays changed by %d after panic unwind", leaked)
			}

			// Also verify snapshot handles are closed via snapshotTracker.
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			tok := newTestTokenizer(t, []int32{7})
			m := &panicAcceptDraftsModel{fakeMTPModel: fakeMTPModel{tok: tok}, updateFirstCache: true}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			r.Sampler.Add(0, sampler.Options{Temperature: 0}, nil)
			var failure any
			mlx.Scoped(func() {
				drafts := []int32{2, 3}
				spec := &speculationSession{
					spec:    &speculation{r: r, slotID: 0, targets: []cache.Cache{fc0, fc1}, deferRollbacks: deferRollbacks},
					drafter: nopDrafter{},
				}
				pos := 0
				defer func() { failure = recover() }()
				r.acceptDrafts([]draftRound{{
					s:          spec,
					position:   &pos,
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(drafts), nil)},
				}}, 0)
			})
			if failure != "forward failed" {
				t.Fatalf("tracked panic = %v, want forward failed", failure)
			}
			if len(tr.all) == 0 {
				t.Fatal("expected captured fake snapshots")
			}
			for i, snap := range tr.all {
				if snap.closeCount != 1 {
					t.Fatalf("snapshot %d closeCount = %d, want 1", i, snap.closeCount)
				}
			}
		})
	}
}

// Verify a secondary panic closing a snapshot during unwind does not mask the
// original failure, marks every row failed, and still closes remaining snapshots.
func TestAcceptDraftsPreservesSecondaryClosePanic(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTestTokenizer(t, []int32{7})
			tr := &snapshotTracker{}
			mkRow := func(throw bool) *trackedTestCache {
				fc := &fakeRewindableCache{tracker: tr}
				fc.feed([]int32{9})
				c := &trackedTestCache{Cache: fc}
				if throw {
					c.closePanicOnTake = "snapshot close failed"
				}
				return c
			}
			row0a, row0b, row1a, row1b := mkRow(true), mkRow(false), mkRow(false), mkRow(false)
			m := &panicAcceptDraftsModel{
				fakeMTPModel: fakeMTPModel{tok: tok},
				onForward: func() {
					for _, c := range []*trackedTestCache{row0a, row0b, row1a, row1b} {
						c.Cache.(*fakeRewindableCache).feed([]int32{1, 2, 3})
					}
				},
			}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			positions := []int{1, 1}
			drafts := []int32{2, 3}
			rounds := make([]draftRound, 2)
			rowTargets := [][]cache.Cache{{row0a, row0b}, {row1a, row1b}}
			for i := range rounds {
				r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
				rounds[i] = draftRound{
					s: &speculationSession{
						spec:    &speculation{r: r, slotID: i, targets: rowTargets[i], deferRollbacks: true},
						drafter: nopDrafter{},
					},
					position:   &positions[i],
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
				}
			}
			var failure any
			func() {
				defer func() { failure = recover() }()
				r.acceptDrafts(rounds, 0)
			}()
			if failure != "forward failed" {
				t.Fatalf("panic = %v, want original forward failure", failure)
			}
			for i, round := range rounds {
				if !round.s.failedVerification || round.s.pendingRollback != nil {
					t.Fatalf("row %d: (%v, %+v), want failedVerification=true and pendingRollback=nil", i, round.s.failedVerification, round.s.pendingRollback)
				}
			}
			for _, c := range []*trackedTestCache{row0a, row0b, row1a, row1b} {
				if len(c.snaps) != 2 {
					t.Fatalf("captured %d snapshots, want 2", len(c.snaps))
				}
				for j, s := range c.snaps {
					if s.closes != 1 {
						t.Fatalf("snapshot %d closeCount = %d, want 1", j, s.closes)
					}
				}
				if rem := c.Cache.TakeSnapshots(); len(rem) != 0 {
					t.Fatalf("retained %d remaining snapshots", len(rem))
				}
			}
		})
	})
}

// Verify panic unwinding after replay.Resolve in a shared verification round
// preserves the original panic rather than rolling back already-resolved caches.
func TestAcceptDraftsPreservesPanicAfterReplayResolve(t *testing.T) {
	for _, deferRollbacks := range []bool{false, true} {
		for _, panicRow := range []int{0, 1} {
			mlxtest.RunSubtest(t, fmt.Sprintf("deferRollbacks=%v/panicRow=%d", deferRollbacks, panicRow), func(t *mlxtest.T) {
				mlx.Scoped(func() {
					tok := newTestTokenizer(t, []int32{7})
					m := &collectiveRecurrentModel{
						fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}},
						conv:         collectiveConv(),
					}
					r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
					defer r.Sampler.Free()
					rounds := make([]draftRound, 2)
					positions := []int{0, 0}
					for i := range rounds {
						cs := m.NewCaches()
						defer cs[0].Free()
						r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
						var d draftSession = nopDrafter{}
						if i == panicRow {
							d = panicCommittedDrafter{}
						}
						drafts := []int32{2, 3, 4}
						rounds[i] = draftRound{
							s:          &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs, deferRollbacks: deferRollbacks}, drafter: d},
							position:   &positions[i],
							current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
							candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
						}
					}
					var failure any
					func() {
						defer func() { failure = recover() }()
						r.acceptDrafts(rounds, 0)
					}()
					if m.deferredWrites != 1 {
						t.Fatalf("deferredWrites = %d, want 1", m.deferredWrites)
					}
					if failure != "drafter commit failed" {
						t.Fatalf("panic = %v, want original drafter commit failure", failure)
					}
					for i, round := range rounds {
						if !round.s.failedVerification {
							t.Fatalf("row %d: failedVerification = false, want true", i)
						}
						if round.s.pendingRollback != nil {
							t.Fatalf("row %d: pendingRollback = %+v, want nil after panic", i, round.s.pendingRollback)
						}
						var cleanupPanic any
						func() {
							defer func() { cleanupPanic = recover() }()
							round.s.drainRollback()
						}()
						if cleanupPanic != nil {
							t.Fatalf("row %d: drainRollback panicked after failed round: %v", i, cleanupPanic)
						}
						if snaps := round.s.spec.targets[0].TakeSnapshots(); len(snaps) != 0 {
							t.Fatalf("row %d: retained %d snapshot slots after panic", i, len(snaps))
						}
					}
				})
			})
		}
	}
}

// Verify a failed restore or throwing snapshot close inside commitSpeculation and
// drainRollback closes every taken handle once and discards later caches cleanly.
func TestCommitSpeculationPreservesRestorePanicAndClosesSnapshots(t *testing.T) {
	for _, viaDrain := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("viaDrain=%v", viaDrain), func(t *mlxtest.T) {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			c0 := &trackedTestCache{Cache: fc0, restorePanic: "restore boom", closePanicOnTake: "close boom"}
			c1 := &trackedTestCache{Cache: fc1, takePanic: "c1 take boom", takePanicOnce: true}
			scheduleSpeculation([]cache.Cache{c0, c1}, 1, 2)
			fc0.feed([]int32{1, 2, 3})
			fc1.feed([]int32{1, 2, 3})
			// Force live rewind Restore(nil, 1) to miss on fc0 by truncating live tokens to 0.
			fc0.tokens = nil

			var failure any
			sess := &speculationSession{
				spec:            &speculation{targets: []cache.Cache{c0, c1}, deferRollbacks: viaDrain},
				pendingRollback: &rollbackPlan{caches: []cache.Cache{c0, c1}, accepted: 0, draftCount: 2, before: 1},
			}
			func() {
				defer func() { failure = recover() }()
				if viaDrain {
					sess.drainRollback()
				} else {
					commitSpeculation([]cache.Cache{c0, c1}, 0, 2, 1)
				}
			}()
			if failure != "restore boom" {
				t.Fatalf("panic = %v, want original restore failure", failure)
			}
			if sess.pendingRollback != nil && viaDrain {
				t.Fatal("pendingRollback remained non-nil after drainRollback")
			}
			if len(tr.all) != 4 {
				t.Fatalf("tracked fake snapshots = %d, want 4", len(tr.all))
			}
			for i, s := range tr.all {
				if s.closeCount != 1 {
					t.Fatalf("fake snapshot %d closeCount = %d, want 1", i, s.closeCount)
				}
			}
			for i, s := range c0.snaps {
				if s.closes != 1 {
					t.Fatalf("c0 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			for i, s := range c1.snaps {
				if s.closes != 1 {
					t.Fatalf("c1 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			if c1.takeCalls != 2 {
				t.Fatalf("c1 takeCalls = %d, want 2 (transient take retry)", c1.takeCalls)
			}
			if rem := fc1.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("c1 retained %d unconsumed snapshots", len(rem))
			}
		})
	}
}

// Verify closing all captured snapshots on full acceptance still closes sibling
// handles and subsequent caches when an earlier snapshot close panics.
func TestCommitSpeculationFullAcceptanceClosesRemainingSnapshots(t *testing.T) {
	for _, viaDrain := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("viaDrain=%v", viaDrain), func(t *mlxtest.T) {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			c0 := &trackedTestCache{Cache: fc0, closePanicOnTake: "close boom"}
			c1 := &trackedTestCache{Cache: fc1}
			scheduleSpeculation([]cache.Cache{c0, c1}, 1, 2)
			fc0.feed([]int32{1, 2, 3})
			fc1.feed([]int32{1, 2, 3})

			var failure any
			sess := &speculationSession{
				spec:            &speculation{targets: []cache.Cache{c0, c1}, deferRollbacks: viaDrain},
				pendingRollback: &rollbackPlan{caches: []cache.Cache{c0, c1}, accepted: 2, draftCount: 2, before: 1},
			}
			func() {
				defer func() { failure = recover() }()
				if viaDrain {
					sess.drainRollback()
				} else {
					commitSpeculation([]cache.Cache{c0, c1}, 2, 2, 1)
				}
			}()
			if failure != "close boom" {
				t.Fatalf("panic = %v, want close boom", failure)
			}
			if viaDrain && sess.pendingRollback != nil {
				t.Fatal("pendingRollback remained non-nil after drainRollback")
			}
			if len(tr.all) != 4 {
				t.Fatalf("tracked fake snapshots = %d, want 4", len(tr.all))
			}
			for i, s := range tr.all {
				if s.closeCount != 1 {
					t.Fatalf("fake snapshot %d closeCount = %d, want 1", i, s.closeCount)
				}
			}
			for i, s := range c0.snaps {
				if s.closes != 1 {
					t.Fatalf("c0 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			for i, s := range c1.snaps {
				if s.closes != 1 {
					t.Fatalf("c1 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			if rem := fc1.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("c1 retained %d unconsumed snapshots", len(rem))
			}
		})
	}
}

// Verify partial snapshot scheduling cleans up newly scheduled caches without
// disturbing unrelated schedules or unvisited DFlash sessions.
func TestPartialSchedulePreservesUnrelatedSchedule(t *testing.T) {
	mlxtest.RunSubtest(t, "scheduleSpeculation", func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			// Pre-schedule pre with an existing captured snapshot, which causes
			// PrepareSnapshots([1, 2]) to reject it.
			pre := cache.NewKVCache()
			defer pre.Free()
			zero := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1)
			pre.PrepareSnapshots([]int{1})
			pre.Update(nil, zero, zero)

			var failure any
			func() {
				defer func() { failure = recover() }()
				scheduleSpeculation([]cache.Cache{fc0, pre}, 1, 2)
			}()
			if !strings.Contains(fmt.Sprint(failure), "previous schedule not drained") {
				t.Fatalf("panic = %v, want previous schedule conflict", failure)
			}
			if snaps := fc0.TakeSnapshots(); len(snaps) != 0 {
				t.Fatalf("fc0 retained %d partially scheduled snapshots", len(snaps))
			}
			// The pre-existing schedule on pre must remain intact and closable.
			preSnaps := pre.TakeSnapshots()
			if len(preSnaps) != 1 || preSnaps[0] == nil {
				t.Fatalf("unrelated pre-existing schedule was lost: %+v", preSnaps)
			}
			preSnaps[0].Close()
		})
	})

	mlxtest.RunSubtest(t, "dflashBatchMidPrepare", func(t *mlxtest.T) {
		mlx.Scoped(func() {
			sessions := make([]*dflashDraftSession, 3)
			currents := make([]*mlx.Array, 3)
			draft := &panicBatchScheduleBlockDraft{
				panicBlockDraft: &panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6}},
				failRow:         1,
			}
			tok := newTestTokenizer(t, []int32{7})
			r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096), cache: &prefixCache{}}
			defer r.Sampler.Free()
			var cleanupKVs []cache.Cache
			defer func() {
				for _, c := range cleanupKVs {
					c.Free()
				}
			}()
			for i := range sessions {
				r.Sampler.Add(i, sampler.Options{}, nil)
				kvs := draft.NewCaches()
				cleanupKVs = append(cleanupKVs, kvs...)
				s := &speculation{r: r, slotID: i, draft: draft, draftKV: kvs, depth: newDepthController()}
				sessions[i] = newDFlashDrafter(s, draft).open(nil).(*dflashDraftSession)
				sessions[i].committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
				currents[i] = mlx.FromValues([]int32{int32(i + 1)}, 1)
			}
			// Give unvisited row 2 a prior outstanding block cleanly using fakeBlockDraft.
			sessions[2].propose(currents[2], 3)
			if !sessions[2].blockOutstanding {
				t.Fatal("row 2 setup did not leave blockOutstanding=true")
			}
			sessions[2].committed(mlx.FromValues([]int32{2}, 1, 1), oneHotLogits([]int32{2}), 1, nil)

			var failure any
			func() {
				defer func() { failure = recover() }()
				proposeDFlashBatch(sessions, currents, 3, 3)
			}()
			if !strings.Contains(fmt.Sprint(failure), "previous schedule not drained") {
				t.Fatalf("panic = %v, want previous schedule conflict on row 1", failure)
			}
			if sessions[0].blockOutstanding {
				t.Fatal("visited row 0 kept blockOutstanding=true after panic")
			}
			for i, c := range sessions[0].drafter.spec.draftKV {
				if snaps := c.TakeSnapshots(); len(snaps) != 0 {
					t.Fatalf("row 0 draftKV[%d] retained %d snapshots", i, len(snaps))
				}
			}
			if sessions[1].blockOutstanding {
				t.Fatal("partially prepared row 1 set blockOutstanding=true")
			}
			if snaps := sessions[1].drafter.spec.draftKV[0].TakeSnapshots(); len(snaps) != 0 {
				t.Fatalf("row 1 draftKV[0] retained %d partially scheduled snapshots", len(snaps))
			}
			conflictSnaps := sessions[1].drafter.spec.draftKV[1].TakeSnapshots()
			if len(conflictSnaps) != 1 || conflictSnaps[0] == nil {
				t.Fatalf("row 1 draftKV[1] conflict schedule len = %d, want 1", len(conflictSnaps))
			}
			conflictSnaps[0].Close()
			if !sessions[2].blockOutstanding {
				t.Fatal("unvisited row 2 lost its pre-existing blockOutstanding")
			}
			sessions[2].flush()
			if sessions[2].blockOutstanding {
				t.Fatal("row 2 flush did not drain its block")
			}
			if got := sessions[2].ctxOffset; got != 2 {
				t.Fatalf("row 2 ctxOffset after flush = %d, want 2", got)
			}
		})
	})

	mlxtest.RunSubtest(t, "dflashBatchMidCommitBlock", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			draft := &panicBatchScheduleBlockDraft{
				panicBlockDraft: &panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6}},
			}
			tok := newTestTokenizer(t, []int32{7})
			r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096), cache: &prefixCache{}}
			defer r.Sampler.Free()
			kv0 := cache.NewKVCache()
			defer kv0.Free()
			tr1 := &snapshotTracker{}
			fc1a := &fakeRewindableCache{tracker: tr1}
			kv1a := &trackedTestCache{Cache: fc1a, restorePanic: "batch commitBlock failed"}
			fc1b := &fakeRewindableCache{tracker: tr1}
			kv2 := cache.NewKVCache()
			defer kv2.Free()

			kvsByRow := [][]cache.Cache{{kv0}, {kv1a, fc1b}, {kv2}}
			sessions := make([]*dflashDraftSession, 3)
			currents := make([]*mlx.Array, 3)
			mlx.Scoped(func() {
				for i := range sessions {
					r.Sampler.Add(i, sampler.Options{}, nil)
					s := &speculation{r: r, slotID: i, draft: draft, draftKV: kvsByRow[i], depth: newDepthController()}
					sessions[i] = newDFlashDrafter(s, draft).open(nil).(*dflashDraftSession)
					currents[i] = mlx.FromValues([]int32{int32(i + 1)}, 1)
				}
				sessions[0].committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
				scheduleSpeculation(kvsByRow[1], 1, 1)
				fc1a.feed([]int32{1, 9})
				fc1b.feed([]int32{1, 9})
				fc1a.tokens = nil
				sessions[1].ctxOffset = 1
				sessions[1].blockOutstanding = true
				sessions[1].committed(mlx.FromValues([]int32{4}, 1, 1), oneHotLogits([]int32{4}), 1, nil)
				sessions[2].committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)

				var failure any
				func() {
					defer func() { failure = recover() }()
					proposeDFlashBatch(sessions, currents, 3, 3)
				}()
				if failure != "batch commitBlock failed" {
					t.Fatalf("panic = %v, want batch commitBlock failed", failure)
				}
				if sessions[0].blockOutstanding || sessions[0].pending != nil || sessions[0].pendingCount != 0 {
					t.Fatalf("row 0 not aborted cleanly: blockOutstanding=%v pending=%v count=%d", sessions[0].blockOutstanding, sessions[0].pending, sessions[0].pendingCount)
				}
				if snaps := kv0.TakeSnapshots(); len(snaps) != 0 {
					t.Fatalf("row 0 kv0 retained %d snapshots", len(snaps))
				}
				if sessions[1].blockOutstanding || sessions[1].pending != nil || sessions[1].pendingCount != 0 {
					t.Fatalf("row 1 not aborted cleanly: blockOutstanding=%v pending=%v count=%d", sessions[1].blockOutstanding, sessions[1].pending, sessions[1].pendingCount)
				}
				if len(tr1.all) != 2 {
					t.Fatalf("row 1 captured %d snapshots, want 2", len(tr1.all))
				}
				for i, snap := range tr1.all {
					if snap.closeCount != 1 {
						t.Fatalf("row 1 snapshot %d closeCount = %d, want 1", i, snap.closeCount)
					}
				}
				if len(fc1a.TakeSnapshots()) != 0 || len(fc1b.TakeSnapshots()) != 0 {
					t.Fatal("row 1 draftKV retained unclosed snapshots")
				}
				if sessions[2].pending == nil || sessions[2].pendingCount != 1 {
					t.Fatalf("unentered row 2 lost pending state: pending=%v count=%d", sessions[2].pending, sessions[2].pendingCount)
				}
				sessions[2].flush()
				if sessions[2].ctxOffset != 1 || sessions[2].pending != nil {
					t.Fatalf("unentered row 2 flush state = (ctxOffset=%d, pending=%v), want (1, nil)", sessions[2].ctxOffset, sessions[2].pending)
				}
			})
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after dflashBatchMidCommitBlock panic", leaked)
		}
	})
}

// Verify panic unwinding during DFlash proposal forwards clears blockOutstanding
// and drains draftKV snapshots so deferred close does not overwrite the panic.
func TestDFlashProposePreservesPanic(t *testing.T) {
	newSession := func(t *mlxtest.T, slot int, draft model.BlockDraft, draftKV []cache.Cache) (*Runner, *dflashDraftSession) {
		t.Helper()
		tok := newTestTokenizer(t, []int32{7})
		r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096), cache: &prefixCache{}}
		r.Sampler.Add(slot, sampler.Options{}, nil)
		s := &speculation{r: r, slotID: slot, draft: draft, draftKV: draftKV, depth: newDepthController()}
		sess := newDFlashDrafter(s, draft).open(nil).(*dflashDraftSession)
		sess.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		return r, sess
	}

	mlxtest.RunSubtest(t, "single", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			draftKV := []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
			for _, c := range draftKV {
				defer c.Free()
			}
			draft := &panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6, draftCaches: draftKV}}
			var r *Runner
			var sess *dflashDraftSession
			var failure any
			mlx.Scoped(func() {
				r, sess = newSession(t, pipelineSlot, draft, draftKV)
				defer r.Sampler.Free()
				defer func() { failure = recover() }()
				defer sess.close()
				sess.propose(mlx.FromValues([]int32{1}, 1), 3)
			})
			if failure != "draft forward failed" {
				t.Fatalf("panic = %v, want original draft forward failure", failure)
			}
			if sess.blockOutstanding {
				t.Fatal("blockOutstanding = true, want false after panic")
			}
			for i, c := range draftKV {
				if snaps := c.TakeSnapshots(); len(snaps) != 0 {
					t.Fatalf("draftKV[%d] retained %d snapshot slots after panic", i, len(snaps))
				}
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after single DFlash panic", leaked)
		}
	})

	mlxtest.RunSubtest(t, "batch", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			sessions := make([]*dflashDraftSession, 2)
			currents := make([]*mlx.Array, 2)
			draftKVs := make([][]cache.Cache, 2)
			for i := range draftKVs {
				draftKVs[i] = []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
				for _, c := range draftKVs[i] {
					defer c.Free()
				}
			}
			draft := &panicBatchBlockDraft{&panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6}}}
			var runners []*Runner
			var failure any
			mlx.Scoped(func() {
				for i := range sessions {
					var r *Runner
					r, sessions[i] = newSession(t, i, draft, draftKVs[i])
					runners = append(runners, r)
					currents[i] = mlx.FromValues([]int32{int32(i + 1)}, 1)
				}
				defer func() {
					for _, r := range runners {
						r.Sampler.Free()
					}
				}()
				defer func() { failure = recover() }()
				for _, s := range sessions {
					defer s.close()
				}
				proposeDFlashBatch(sessions, currents, 3, 3)
			})
			if failure != "draft forward failed" {
				t.Fatalf("panic = %v, want original draft forward failure", failure)
			}
			for i, s := range sessions {
				if s.blockOutstanding {
					t.Fatalf("session %d: blockOutstanding = true, want false after panic", i)
				}
				for j, c := range draftKVs[i] {
					if snaps := c.TakeSnapshots(); len(snaps) != 0 {
						t.Fatalf("session %d draftKV[%d] retained %d snapshot slots after panic", i, j, len(snaps))
					}
				}
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after batched DFlash panic", leaked)
		}
	})
}

// Verify normal non-panic grammar errors in shared deferred rounds mark
// failedVerification, queue a deferred rollback cleanly, physically rewind KV
// on drain, and isolate healthy rows.
func TestAcceptDraftBatchGrammarFailureDeferredRollback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTestTokenizer(t, []int32{7})
			rec := &collectiveRecurrentModel{
				fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}},
				conv:         collectiveConv(),
			}
			m := &collectiveHybridModel{rec}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			engine, g := testDigitGrammar(t, `{"type":"string"}`)
			r.grammarEngine = engine
			rounds := make([]draftRound, 2)
			positions := []int{0, 0}
			for i := range rounds {
				cs := m.NewCaches()
				for _, c := range cs {
					defer c.Free()
				}
				r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
				drafts := []int32{2, 3, 4}
				rounds[i] = draftRound{
					s:          &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs, deferRollbacks: true}, drafter: nopDrafter{}},
					position:   &positions[i],
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, 3), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
				}
			}
			rounds[0].grammar = g
			out := r.acceptDrafts(rounds, 0)
			if rec.deferredWrites != 1 {
				t.Fatalf("deferredWrites = %d, want 1", rec.deferredWrites)
			}
			if !rounds[0].s.failedVerification || rounds[1].s.failedVerification {
				t.Fatal("failed verification was not isolated to the rejected row")
			}
			if out[0].err == nil || !strings.Contains(out[0].err.Error(), "token mask rejects every vocabulary token") || len(out[0].results) != 0 || positions[0] != 0 {
				t.Fatalf("failed row: %+v position %d", out[0], positions[0])
			}
			plan0 := rounds[0].s.pendingRollback
			if plan0 == nil || plan0.accepted != 0 || plan0.draftCount != 3 || plan0.before != 1 {
				t.Fatalf("failed row pendingRollback = %+v, want accepted=0 draftCount=3 before=1", plan0)
			}
			// Before drain, KV still reflects the 4 speculative tokens; drain physically rewinds to 1.
			if got := rounds[0].s.spec.targets[1].Offset(); got != 4 {
				t.Fatalf("failed row KV offset before drain = %d, want 4", got)
			}
			rounds[0].s.drainRollback()
			if rounds[0].s.pendingRollback != nil {
				t.Fatal("failed row pendingRollback remained set after drain")
			}
			if rounds[0].s.spec.targets[0].Offset() != 1 || rounds[0].s.spec.targets[1].Offset() != 1 {
				t.Fatalf("failed row offsets = (%d, %d), want (1, 1) after drainRollback",
					rounds[0].s.spec.targets[0].Offset(), rounds[0].s.spec.targets[1].Offset())
			}
			if out[1].err != nil || !slices.Equal(resultIDs(out[1].results), []int32{2, 3, 4, 5}) || positions[1] != 4 {
				t.Fatalf("healthy row: %+v position %d", out[1], positions[1])
			}
			rounds[1].s.drainRollback()
			if rounds[1].s.pendingRollback != nil {
				t.Fatal("healthy row pendingRollback remained set after drain")
			}
			if rounds[1].s.spec.targets[0].Offset() != 4 || rounds[1].s.spec.targets[1].Offset() != 4 {
				t.Fatalf("healthy row offsets = (%d, %d), want (4, 4) after drainRollback",
					rounds[1].s.spec.targets[0].Offset(), rounds[1].s.spec.targets[1].Offset())
			}
			for i, round := range rounds {
				for l, c := range round.s.spec.targets {
					if snapshots := c.TakeSnapshots(); len(snapshots) != 0 {
						for _, snapshot := range snapshots {
							if snapshot != nil {
								snapshot.Close()
							}
						}
						t.Errorf("row %d layer %d left %d snapshot slots", i, l, len(snapshots))
					}
				}
			}
		})
	})
}

type panicAheadDrafter struct {
	nopDrafter
	drafted      []*mlx.Array
	heldScope    *mlx.Scope
	proposeCalls int
	holdCalls    int
	dropCalls    int
	holdPanic    string
	dropPanic    string
}

func (d *panicAheadDrafter) proposeAhead(_, _, _, _ *mlx.Array, _, _ int, _ bool) (outcome, drafted []*mlx.Array) {
	d.proposeCalls++
	d.drafted = []*mlx.Array{mlx.FromValues([]int32{9, 10}, 1, 2)}
	return []*mlx.Array{mlx.FromValues([]int32{1}, 1)}, d.drafted
}

func (d *panicAheadDrafter) holdAhead() {
	d.holdCalls++
	d.heldScope = mlx.NewScope()
	d.heldScope.Attach(d.drafted...)
	if d.holdPanic != "" {
		panic(d.holdPanic)
	}
}

func (d *panicAheadDrafter) dropAhead() {
	d.dropCalls++
	d.heldScope.Close()
	d.heldScope = nil
	d.drafted = nil
	if d.dropPanic != "" {
		panic(d.dropPanic)
	}
}

func (d *panicAheadDrafter) committedVerified(_, _, _ *mlx.Array, _ int) {
	panic("ahead committedVerified failed")
}

// Verify panic unwinding in acceptDrafts drops any held ahead proposal,
// closes its held scope and captured cache snapshots, and preserves the
// primary failure both before and after target snapshot consumption and when
// dropAhead itself panics.
func TestAcceptDraftsPreservesPanicDropsHeldAhead(t *testing.T) {
	cases := []struct {
		name      string
		holdPanic string
		dropPanic string
		wantPanic string
	}{
		{name: "committedVerified/cleanDrop", wantPanic: "ahead committedVerified failed"},
		{name: "committedVerified/panicOnDrop", dropPanic: "dropAhead failed", wantPanic: "ahead committedVerified failed"},
		{name: "holdAhead/cleanDrop", holdPanic: "holdAhead failed", wantPanic: "holdAhead failed"},
		{name: "holdAhead/panicOnDrop", holdPanic: "holdAhead failed", dropPanic: "dropAhead failed", wantPanic: "holdAhead failed"},
	}
	for _, tc := range cases {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			mlx.DefaultStream().Synchronize()
			baseline := mlx.LiveArrays()
			func() {
				tr := &snapshotTracker{}
				fc := &fakeRewindableCache{tracker: tr}
				tok := newTestTokenizer(t, []int32{7})
				m := &fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				r.Sampler.Add(0, sampler.Options{Temperature: 0}, nil)
				d := &panicAheadDrafter{holdPanic: tc.holdPanic, dropPanic: tc.dropPanic}
				var spec *speculationSession
				var failure any
				mlx.Scoped(func() {
					drafts := []int32{2, 3, 4}
					spec = &speculationSession{
						spec:       &speculation{r: r, slotID: 0, targets: []cache.Cache{fc}},
						drafter:    d,
						fixedDepth: true,
						limit:      2,
						stats:      specStats{iterations: 1},
					}
					pos := 0
					defer func() { failure = recover() }()
					r.acceptDrafts([]draftRound{{
						s:          spec,
						position:   &pos,
						current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
						candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(drafts), nil)},
					}}, 10)
				})
				if failure != tc.wantPanic {
					t.Fatalf("panic = %v, want %q", failure, tc.wantPanic)
				}
				if d.proposeCalls != 1 || d.holdCalls != 1 || d.dropCalls != 1 {
					t.Fatalf("ahead calls = (propose=%d, hold=%d, drop=%d), want (1, 1, 1)", d.proposeCalls, d.holdCalls, d.dropCalls)
				}
				if !spec.failedVerification || spec.pendingRollback != nil {
					t.Fatalf("session state = (%v, %+v), want failedVerification=true, pendingRollback=nil", spec.failedVerification, spec.pendingRollback)
				}
				if len(tr.all) == 0 {
					t.Fatal("expected captured fake snapshots")
				}
				for i, snap := range tr.all {
					if snap.closeCount != 1 {
						t.Fatalf("snapshot %d closeCount = %d, want 1", i, snap.closeCount)
					}
				}
				if rem := fc.TakeSnapshots(); len(rem) != 0 {
					t.Fatalf("retained %d remaining snapshots", len(rem))
				}
			}()
			mlx.DefaultStream().Synchronize()
			if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
				t.Fatalf("live MLX arrays changed by %d after ahead panic unwind", leaked)
			}
		})
	}
}

type panicAdoptAheadDraft struct {
	*fakeBlockDraft
	forwardCalls int
	commitCalls  int
}

func (d *panicAdoptAheadDraft) Forward(b *batch.Batch, targets, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	d.forwardCalls++
	return d.fakeBlockDraft.Forward(b, targets, draftCaches)
}

func (d *panicAdoptAheadDraft) ForwardAhead(b *batch.Batch, _ *mlx.Array, _ []cache.Layer) (*mlx.Array, []*mlx.Array, []*mlx.Array) {
	n := b.InputIDs.Dim(1)
	preds := make([]int32, n)
	for i := range preds {
		preds[i] = int32(i + 1)
	}
	return oneHotLogits(preds), []*mlx.Array{mlx.FromValues([]float32{1, 2}, 1, 2)}, []*mlx.Array{mlx.FromValues([]float32{3, 4}, 1, 2)}
}

func (d *panicAdoptAheadDraft) CommitContext(_ int, _ int, _, _ []*mlx.Array, _ []cache.Layer) {
	d.commitCalls++
	panic("CommitContext failed")
}

// Verify a panic during adoptAhead closes the orphaned ahead scope, aborts
// pending features without flushing, and preserves the original panic.
func TestDFlashAdoptAheadPreservesPanicAndClosesScope(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			r := mtpTestRunner(t, map[int32]int32{1: 2, 2: 3, 3: 4}, []int32{7}, sampler.Options{})
			caches, _ := newMTPTestCaches(2)
			draft := &panicAdoptAheadDraft{fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3, 3: 4}, blockSize: 4, maskToken: 6, draftCaches: caches[1:]}}
			r.cache.caches = caches
			r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
			session := r.spec.drafter.open(nil).(*dflashDraftSession)
			var failure any
			mlx.Scoped(func() {
				_, drafted := session.proposeAhead(
					oneHotLogits([]int32{1, 2, 3}),
					mlx.FromValues([]int32{1, 0}, 1, 2),
					mlx.FromValues([]int32{2, 3}, 1, 2),
					mlx.FromValues([]int32{4}, 1),
					0, 2, false,
				)
				if len(drafted) == 0 || session.ahead == nil {
					t.Fatal("expected proposeAhead to stage ahead proposal")
				}
				session.holdAhead()
				session.committed(mlx.FromValues([]int32{1, 2}, 1, 2), oneHotLogits([]int32{1, 2}), 0, nil)
				defer func() { failure = recover() }()
				session.propose(mlx.FromValues([]int32{3}, 1), 2)
			})
			if failure != "CommitContext failed" {
				t.Fatalf("panic = %v, want CommitContext failed", failure)
			}
			if draft.commitCalls != 1 {
				t.Fatalf("commitCalls = %d, want 1", draft.commitCalls)
			}
			if session.ahead != nil || session.pending != nil || session.pendingCount != 0 {
				t.Fatalf("session retained state after adoptAhead panic: ahead=%v pending=%v count=%d", session.ahead, session.pending, session.pendingCount)
			}
			session.close()
			if draft.forwardCalls != 0 {
				t.Fatalf("unexpected draft Forward calls (%d) during close after adoptAhead panic", draft.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after adoptAhead panic", leaked)
		}
	})
}

type panicVerifiedBlockDraft struct {
	*fakeBlockDraft
	forwardCalls  int
	verifiedCalls int
}

func (d *panicVerifiedBlockDraft) Forward(b *batch.Batch, targets, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	d.forwardCalls++
	return d.fakeBlockDraft.Forward(b, targets, draftCaches)
}

func (d *panicVerifiedBlockDraft) ForwardVerified(_ *batch.Batch, _ int, _ []cache.Layer) *mlx.Array {
	d.verifiedCalls++
	panic("ForwardVerified failed")
}

// Verify panics in ForwardVerified or commitBlock abort buffered pending rows
// without running a subsequent flush Forward against partially updated caches.
func TestDFlashForwardVerifiedAndCommitBlockPanicAbortsPending(t *testing.T) {
	mlxtest.RunSubtest(t, "forwardVerified", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			r := mtpTestRunner(t, map[int32]int32{1: 2, 2: 3}, []int32{7}, sampler.Options{})
			caches, _ := newMTPTestCaches(2)
			draft := &panicVerifiedBlockDraft{fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3}, blockSize: 4, maskToken: 6, draftCaches: caches[1:]}}
			r.cache.caches = caches
			r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
			session := r.spec.drafter.open(nil).(*dflashDraftSession)
			var failure any
			mlx.Scoped(func() {
				session.committedVerified(
					mlx.FromValues([]int32{1, 2}, 1, 2),
					oneHotLogits([]int32{1, 2}),
					oneHotLogits([]int32{1, 2, 3}),
					0,
				)
				defer func() { failure = recover() }()
				session.propose(mlx.FromValues([]int32{2}, 1), 2)
			})
			if failure != "ForwardVerified failed" {
				t.Fatalf("panic = %v, want ForwardVerified failed", failure)
			}
			if draft.verifiedCalls != 1 {
				t.Fatalf("verifiedCalls = %d, want 1", draft.verifiedCalls)
			}
			if session.pending != nil || session.verified != nil || session.pendingCount != 0 {
				t.Fatalf("session retained pending state: pending=%v verified=%v count=%d", session.pending, session.verified, session.pendingCount)
			}
			session.close()
			if draft.forwardCalls != 0 {
				t.Fatalf("unexpected draft Forward calls (%d) during close after ForwardVerified panic", draft.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after ForwardVerified panic", leaked)
		}
	})

	mlxtest.RunSubtest(t, "commitBlock", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			kv0 := &trackedTestCache{Cache: fc0, restorePanic: "draftKV restore failed"}
			kv1 := &fakeRewindableCache{tracker: tr}
			r := mtpTestRunner(t, map[int32]int32{1: 2, 2: 3}, []int32{7}, sampler.Options{})
			target := &fakeRewindableCache{tracker: &snapshotTracker{}}
			draftKV := []cache.Cache{kv0, kv1}
			draft := &panicVerifiedBlockDraft{fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3}, blockSize: 4, maskToken: 6, draftCaches: draftKV}}
			r.cache.caches = []cache.Cache{target, kv0, kv1}
			r.spec = newSpeculation(r, pipelineSlot, draft, []cache.Cache{target}, draftKV)
			session := r.spec.drafter.open(nil).(*dflashDraftSession)
			scheduleSpeculation(draftKV, 1, 1)
			fc0.feed([]int32{1, 9})
			kv1.feed([]int32{1, 9})
			// Force live rewind Restore(nil, 1) to miss on fc0 so snapshot Restore panics.
			fc0.tokens = nil
			session.ctxOffset = 1
			session.blockOutstanding = true
			var failure any
			mlx.Scoped(func() {
				session.committed(mlx.FromValues([]int32{4}, 1, 1), oneHotLogits([]int32{4}), 1, nil)
				defer func() { failure = recover() }()
				session.propose(mlx.FromValues([]int32{4}, 1), 2)
			})
			if failure != "draftKV restore failed" {
				t.Fatalf("panic = %v, want draftKV restore failed", failure)
			}
			if session.blockOutstanding {
				t.Fatal("blockOutstanding remained true after commitBlock panic")
			}
			if session.pending != nil || session.pendingCount != 0 {
				t.Fatalf("session retained pending state: pending=%v count=%d", session.pending, session.pendingCount)
			}
			if len(tr.all) != 2 {
				t.Fatalf("captured %d snapshots, want 2", len(tr.all))
			}
			for i, snap := range tr.all {
				if snap.closeCount != 1 {
					t.Fatalf("snapshot %d closeCount = %d, want 1", i, snap.closeCount)
				}
			}
			if len(kv0.Cache.TakeSnapshots()) != 0 || len(kv1.TakeSnapshots()) != 0 {
				t.Fatal("draftKV retained unclosed snapshots after commitBlock panic")
			}
			session.close()
			if draft.forwardCalls != 0 {
				t.Fatalf("unexpected draft Forward calls (%d) during close after commitBlock panic", draft.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after commitBlock panic", leaked)
		}
	})

	mlxtest.RunSubtest(t, "settleCommitBlock", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			kv0 := &trackedTestCache{Cache: fc0, restorePanic: "draftKV restore failed"}
			kv1 := &fakeRewindableCache{tracker: tr}
			r := mtpTestRunner(t, map[int32]int32{1: 2, 2: 3}, []int32{7}, sampler.Options{})
			target := &fakeRewindableCache{tracker: &snapshotTracker{}}
			draftKV := []cache.Cache{kv0, kv1}
			draft := &panicVerifiedBlockDraft{fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3}, blockSize: 4, maskToken: 6, draftCaches: draftKV}}
			r.cache.caches = []cache.Cache{target, kv0, kv1}
			r.spec = newSpeculation(r, pipelineSlot, draft, []cache.Cache{target}, draftKV)
			session := r.spec.drafter.open(nil).(*dflashDraftSession)
			scheduleSpeculation(draftKV, 1, 1)
			fc0.feed([]int32{1, 9})
			kv1.feed([]int32{1, 9})
			fc0.tokens = nil
			session.ctxOffset = 1
			session.blockOutstanding = true
			var failure any
			mlx.Scoped(func() {
				session.committed(mlx.FromValues([]int32{4}, 1, 1), oneHotLogits([]int32{4}), 1, nil)
				defer func() { failure = recover() }()
				session.settle(nil)
			})
			if failure != "draftKV restore failed" {
				t.Fatalf("panic = %v, want draftKV restore failed", failure)
			}
			if session.blockOutstanding {
				t.Fatal("blockOutstanding remained true after settle commitBlock panic")
			}
			if session.pending != nil || session.pendingCount != 0 {
				t.Fatalf("session retained pending state: pending=%v count=%d", session.pending, session.pendingCount)
			}
			if len(tr.all) != 2 {
				t.Fatalf("captured %d snapshots, want 2", len(tr.all))
			}
			for i, snap := range tr.all {
				if snap.closeCount != 1 {
					t.Fatalf("snapshot %d closeCount = %d, want 1", i, snap.closeCount)
				}
			}
			if len(kv0.Cache.TakeSnapshots()) != 0 || len(kv1.TakeSnapshots()) != 0 {
				t.Fatal("draftKV retained unclosed snapshots after settle commitBlock panic")
			}
			session.close()
			if draft.forwardCalls != 0 {
				t.Fatalf("unexpected draft Forward calls (%d) during close after settle commitBlock panic", draft.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after settle commitBlock panic", leaked)
		}
	})
}

// Verify a TakeSnapshots panic inside commitSpeculation preserves the primary
// panic, still discards subsequent caches, and (for transient failures)
// reclaims snapshots from the failing cache as well.
func TestCommitSpeculationPreservesTakeSnapshotsPanic(t *testing.T) {
	for _, transient := range []bool{false, true} {
		name := "persistent"
		if transient {
			name = "transient"
		}
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			tr0 := &snapshotTracker{}
			tr1 := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr0}
			fc1 := &fakeRewindableCache{tracker: tr1}
			c0 := &trackedTestCache{Cache: fc0, takePanic: "take boom", takePanicOnce: transient}
			c1 := &trackedTestCache{Cache: fc1}
			scheduleSpeculation([]cache.Cache{c0, c1}, 1, 2)
			fc0.feed([]int32{1, 2, 3})
			fc1.feed([]int32{1, 2, 3})

			var failure any
			func() {
				defer func() { failure = recover() }()
				commitSpeculation([]cache.Cache{c0, c1}, 0, 2, 1)
			}()
			if failure != "take boom" {
				t.Fatalf("panic = %v, want take boom", failure)
			}
			if len(tr1.all) != 2 {
				t.Fatalf("c1 captured %d snapshots, want 2", len(tr1.all))
			}
			for i, s := range tr1.all {
				if s.closeCount != 1 {
					t.Fatalf("c1 snapshot %d closeCount = %d, want 1", i, s.closeCount)
				}
			}
			if rem := fc1.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("c1 retained %d unclosed snapshots", len(rem))
			}
			if transient {
				if len(tr0.all) != 2 {
					t.Fatalf("c0 captured %d snapshots, want 2", len(tr0.all))
				}
				for i, s := range tr0.all {
					if s.closeCount != 1 {
						t.Fatalf("c0 snapshot %d closeCount = %d, want 1", i, s.closeCount)
					}
				}
				if rem := fc0.TakeSnapshots(); len(rem) != 0 {
					t.Fatalf("c0 retained %d unclosed snapshots after transient take panic", len(rem))
				}
			}
		})
	}
}

// Verify a panic in a later batch row during acceptDrafts aborts earlier
// DFlash sessions that already buffered pending rows or held draft blocks.
func TestAcceptDraftsPanicAbortsEarlierDFlashRow(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			tr0 := &snapshotTracker{}
			kv0 := &fakeRewindableCache{tracker: tr0}
			row0Draft := &panicVerifiedBlockDraft{
				fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}, blockSize: 4, maskToken: 6, draftCaches: []cache.Cache{kv0}},
			}

			rounds := make([]draftRound, 2)
			positions := []int{0, 0}
			var row0Session *dflashDraftSession
			mlx.Scoped(func() {
				tok := newTestTokenizer(t, []int32{7})
				m := &collectiveRecurrentModel{
					fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}},
					conv:         collectiveConv(),
				}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				for i := range rounds {
					cs := m.NewCaches()
					defer cs[0].Free()
					r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
					var d draftSession
					if i == 0 {
						s0 := &speculation{r: r, slotID: 0, targets: cs, draft: row0Draft, draftKV: []cache.Cache{kv0}, depth: newDepthController(), deferRollbacks: true}
						row0Session = newDFlashDrafter(s0, row0Draft).open(nil).(*dflashDraftSession)
						scheduleSpeculation([]cache.Cache{kv0}, 1, 1)
						kv0.feed([]int32{1, 9})
						row0Session.blockOutstanding = true
						d = row0Session
					} else {
						d = panicCommittedDrafter{}
					}
					drafts := []int32{2, 3, 4}
					rounds[i] = draftRound{
						s:          &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs, deferRollbacks: true}, drafter: d},
						position:   &positions[i],
						current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
						candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
					}
				}
				var failure any
				func() {
					defer func() { failure = recover() }()
					r.acceptDrafts(rounds, 0)
				}()
				if failure != "drafter commit failed" {
					t.Fatalf("panic = %v, want drafter commit failed", failure)
				}
			})
			if row0Session.pending != nil || row0Session.pendingCount != 0 || row0Session.blockOutstanding {
				t.Fatalf("row 0 DFlash session retained state: pending=%v count=%d blockOutstanding=%v",
					row0Session.pending, row0Session.pendingCount, row0Session.blockOutstanding)
			}
			if len(tr0.all) != 1 || tr0.all[0].closeCount != 1 {
				t.Fatalf("row 0 draftKV snapshots = %+v, want 1 closed once", tr0.all)
			}
			if rem := kv0.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("row 0 kv0 retained %d unclosed snapshots", len(rem))
			}
			for i, round := range rounds {
				if !round.s.failedVerification || round.s.pendingRollback != nil {
					t.Fatalf("row %d: (%v, %+v), want failedVerification=true and pendingRollback=nil", i, round.s.failedVerification, round.s.pendingRollback)
				}
				var cleanupPanic any
				func() {
					defer func() { cleanupPanic = recover() }()
					round.s.drainRollback()
				}()
				if cleanupPanic != nil {
					t.Fatalf("row %d: drainRollback panicked after failed round: %v", i, cleanupPanic)
				}
			}
			row0Session.close()
			if row0Draft.forwardCalls != 0 {
				t.Fatalf("unexpected row 0 draft Forward calls (%d) during close after batch panic", row0Draft.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after acceptDrafts batch panic", leaked)
		}
	})
}

// Verify an early panic in acceptDrafts (during drainRollback before
// cache.Batch or scheduleSpeculation) still aborts DFlash sessions, invalidates
// all rounds, and discards undrained pendingRollback schedules.
func TestAcceptDraftsEarlyPanicCleansUpDFlashAndPendingRollbacks(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			tr0, tr1 := &snapshotTracker{}, &snapshotTracker{}
			fc0, fc1 := &fakeRewindableCache{tracker: tr0}, &fakeRewindableCache{tracker: tr1}
			kv0 := &trackedTestCache{Cache: fc0, restorePanic: "early drain failed"}
			scheduleSpeculation([]cache.Cache{kv0}, 1, 1)
			fc0.feed([]int32{1, 9})
			fc0.tokens = nil
			scheduleSpeculation([]cache.Cache{fc1}, 1, 1)
			fc1.feed([]int32{1, 9})

			dtr0, dtr1 := &snapshotTracker{}, &snapshotTracker{}
			dkv0, dkv1 := &fakeRewindableCache{tracker: dtr0}, &fakeRewindableCache{tracker: dtr1}
			draft0 := &panicVerifiedBlockDraft{fakeBlockDraft: &fakeBlockDraft{blockSize: 4, maskToken: 6, draftCaches: []cache.Cache{dkv0}}}
			draft1 := &panicVerifiedBlockDraft{fakeBlockDraft: &fakeBlockDraft{blockSize: 4, maskToken: 6, draftCaches: []cache.Cache{dkv1}}}

			var sess0, sess1 *dflashDraftSession
			rounds := make([]draftRound, 2)
			positions := []int{1, 1}
			mlx.Scoped(func() {
				tok := newTestTokenizer(t, []int32{7})
				r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				targetCaches := [][]cache.Cache{{kv0}, {fc1}}
				draftCaches := [][]cache.Cache{{dkv0}, {dkv1}}
				draftsByRow := []*panicVerifiedBlockDraft{draft0, draft1}
				sessions := make([]*dflashDraftSession, 2)
				for i := range rounds {
					r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
					s := &speculation{
						r:              r,
						slotID:         i,
						targets:        targetCaches[i],
						draft:          draftsByRow[i],
						draftKV:        draftCaches[i],
						depth:          newDepthController(),
						deferRollbacks: true,
					}
					ds := newDFlashDrafter(s, draftsByRow[i]).open(nil).(*dflashDraftSession)
					scheduleSpeculation(draftCaches[i], 1, 1)
					draftCaches[i][0].(*fakeRewindableCache).feed([]int32{1, 9})
					ds.blockOutstanding = true
					ds.committed(mlx.FromValues([]int32{4}, 1, 1), oneHotLogits([]int32{4}), 0, nil)
					sessions[i] = ds
					draftIDs := []int32{2, 3}
					rounds[i] = draftRound{
						s: &speculationSession{
							spec:            s,
							drafter:         ds,
							pendingRollback: &rollbackPlan{caches: targetCaches[i], accepted: 0, draftCount: 1, before: 1},
						},
						position:   &positions[i],
						current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
						candidates: &draftCandidates{tokens: mlx.FromValues(draftIDs, 1, len(draftIDs)), dist: r.Sampler.Distribution(i, oneHotLogits(draftIDs), nil)},
					}
				}
				sess0, sess1 = sessions[0], sessions[1]
				var failure any
				func() {
					defer func() { failure = recover() }()
					r.acceptDrafts(rounds, 0)
				}()
				if failure != "early drain failed" {
					t.Fatalf("panic = %v, want early drain failed", failure)
				}
			})
			for i, round := range rounds {
				if !round.s.failedVerification || round.s.pendingRollback != nil {
					t.Fatalf("row %d: (%v, %+v), want failedVerification=true and pendingRollback=nil", i, round.s.failedVerification, round.s.pendingRollback)
				}
			}
			for i, tr := range []*snapshotTracker{tr0, tr1, dtr0, dtr1} {
				if len(tr.all) != 1 || tr.all[0].closeCount != 1 {
					t.Fatalf("tracker %d snapshots = %+v, want 1 closed once", i, tr.all)
				}
			}
			if len(fc0.TakeSnapshots()) != 0 || len(fc1.TakeSnapshots()) != 0 || len(dkv0.TakeSnapshots()) != 0 || len(dkv1.TakeSnapshots()) != 0 {
				t.Fatal("retained unclosed snapshots after early acceptDrafts panic")
			}
			for i, ds := range []*dflashDraftSession{sess0, sess1} {
				if ds.pending != nil || ds.pendingCount != 0 || ds.blockOutstanding {
					t.Fatalf("DFlash session %d retained state: pending=%v count=%d blockOutstanding=%v",
						i, ds.pending, ds.pendingCount, ds.blockOutstanding)
				}
				ds.close()
			}
			if draft0.forwardCalls != 0 || draft1.forwardCalls != 0 {
				t.Fatalf("unexpected draft Forward calls (%d, %d) during close after early panic", draft0.forwardCalls, draft1.forwardCalls)
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after early acceptDrafts panic", leaked)
		}
	})
}

type panicSelectAheadDraft struct {
	*fakeBlockDraft
	r           *Runner
	advancedPos uint64
}

func (d *panicSelectAheadDraft) ForwardAhead(b *batch.Batch, _ *mlx.Array, _ []cache.Layer) (*mlx.Array, []*mlx.Array, []*mlx.Array) {
	n := b.InputIDs.Dim(1)
	preds := make([]int32, n)
	for i := range preds {
		preds[i] = int32(i + 1)
	}
	return oneHotLogits(preds), nil, nil
}

func (d *panicSelectAheadDraft) CommitContext(_ int, _ int, _, _ []*mlx.Array, _ []cache.Layer) {}

func (d *panicSelectAheadDraft) Select(_, _, _ *mlx.Array, choose func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array)) (*mlx.Array, *mlx.Array, *mlx.Array) {
	ids := mlx.FromValues([]int32{1, 2, 3, 4}, 1, 4)
	scores := mlx.FromValues([]float32{1, 2, 3, 4}, 1, 4)
	tokens, _ := choose(ids, scores)
	mlx.Eval(tokens)
	d.advancedPos = d.r.Sampler.RandomPosition(pipelineSlot)
	panic("selectBlock failed")
}

// Verify a panic inside proposeAhead's selectBlock restores the provisional
// seeded sampler position instead of leaving ahead draws consumed.
func TestDFlashProposeAheadPanicRestoresSamplerPosition(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := mtpTestRunner(t, map[int32]int32{1: 2, 2: 3}, []int32{7}, sampler.Options{Temperature: 0.9, TopK: 4, Seed: 42, UseSeed: true})
		caches, _ := newMTPTestCaches(2)
		draft := &panicSelectAheadDraft{
			fakeBlockDraft: &fakeBlockDraft{predict: map[int32]int32{1: 2, 2: 3}, blockSize: 4, maskToken: 6, draftCaches: caches[1:]},
			r:              r,
		}
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, draft, caches[:1], caches[1:])
		session := r.spec.drafter.open(nil).(*dflashDraftSession)
		from := r.Sampler.RandomPosition(pipelineSlot)
		var failure any
		mlx.Scoped(func() {
			defer func() { failure = recover() }()
			session.proposeAhead(
				oneHotLogits([]int32{1, 2, 3}),
				mlx.FromValues([]int32{1, 0}, 1, 2),
				mlx.FromValues([]int32{2, 3}, 1, 2),
				mlx.FromValues([]int32{4}, 1),
				0, 2, false,
			)
		})
		if failure != "selectBlock failed" {
			t.Fatalf("panic = %v, want selectBlock failed", failure)
		}
		if draft.advancedPos == from {
			t.Fatalf("expected selectBlock draw to advance sampler position past %d", from)
		}
		if got := r.Sampler.RandomPosition(pipelineSlot); got != from {
			t.Fatalf("sampler random position = %d after selectBlock panic, want restored %d", got, from)
		}
	})
}
