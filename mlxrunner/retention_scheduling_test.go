package mlxrunner

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestSnapshotRetentionScheduling(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("adaptive host-memory retention requires Metal")
		}
		c := nativeRetentionHistory()
		defer c.close()
		s := &batchScheduler{r: &Runner{parallel: 2}, slots: []*batchSlot{{cache: c}}}
		s.trimSnapshots(nil, -1)
		if s.memory == nil || s.snapshotTimer == nil || s.r.snapshotLimit() != math.MaxInt64 {
			t.Fatal("first observation did not establish maintenance and the new-slot allowance")
		}
		defer s.memory.Close()
		defer s.snapshotTimer.Stop()
		monitor, timer := s.memory, s.snapshotTimer
		for range 3 {
			if got := s.r.snapshotLimit(); got != math.MaxInt64 {
				t.Fatalf("new slot allowance = %d", got)
			}
		}
		// Expire the actual timer without sleeping for the observation cadence.
		timer.Reset(0)
		select {
		case <-timer.C:
		case <-time.After(5 * time.Second):
			t.Fatal("maintenance timer did not wake the scheduler")
		}
		s.trimSnapshots(nil, -1)
		if s.memory != monitor || s.snapshotTimer != timer {
			t.Fatal("maintenance replaced the monitor or timer")
		}
	})
}

func TestCachelessSchedulerDoesNotInitializeRetention(t *testing.T) {
	s := &batchScheduler{r: &Runner{}, slots: []*batchSlot{{}}}
	s.trimSnapshots(nil, -1)
	s.trimSnapshots(request{}, 0)
	if s.memory != nil || s.snapshotTimer != nil {
		t.Fatal("cacheless scheduler initialized retention")
	}
}

func TestSnapshotLimitBeforeObservation(t *testing.T) {
	for _, parallel := range []int{0, 1, 4} {
		r := &Runner{parallel: parallel}
		if got, want := r.snapshotLimit(), maxPagedOutBytes/int64(max(1, parallel)); got != want {
			t.Fatalf("parallel %d: initial allowance = %d, want %d", parallel, got, want)
		}
	}
}

func TestSnapshotLimitUsesMLXCacheLimit(t *testing.T) {
	t.Setenv("OLLAMA_MLX_CACHE_LIMIT", "1073741824")
	r := &Runner{parallel: 4}
	if got := r.snapshotLimit(); got != 1073741824 {
		t.Fatalf("snapshot limit = %d, want 1073741824", got)
	}

	t.Setenv("OLLAMA_MLX_CACHE_LIMIT", "")
	if got, want := r.snapshotLimit(), maxPagedOutBytes/int64(max(1, r.parallel)); got != want {
		t.Fatalf("snapshot limit = %d, want %d when unset", got, want)
	}
}

func TestMLXCacheLimitAppliesWithoutEviction(t *testing.T) {
	gen, score := newPrefixCache(nil), newPrefixCache(nil)
	gen.ensureRoot()
	score.ensureRoot()
	s := &batchScheduler{r: &Runner{parallel: 1}, slots: []*batchSlot{{cache: gen, scoreCache: score}}}
	s.enforceCacheLimit(s.cacheSlots(), nil, nil, -1, 1<<20)
	for _, c := range []*prefixCache{gen, score} {
		if c.limitBytes != 1<<20 {
			t.Fatalf("cache limit = %d, want %d", c.limitBytes, 1<<20)
		}
		if c.pagedOutBytes != 0 {
			t.Fatalf("cache with no history retained %d bytes", c.pagedOutBytes)
		}
	}
}

func TestMLXCacheLimitEvictsRetainedHistory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU allocator counters required")
		}
		c := nativeRetentionHistory()
		defer c.close()
		if len(c.activePath) < 2 {
			t.Fatal("fixture has no history")
		}
		end := c.activePath[len(c.activePath)-1].endOffset
		before := c.pagedOutBytes
		if before == 0 {
			t.Fatal("fixture has no retained history")
		}
		limit := before * 2 / 3
		s := &batchScheduler{r: &Runner{parallel: 1}, slots: []*batchSlot{{cache: c}}}
		// The incoming request matches the oldest checkpoint; a hard limit may
		// still evict it, but only after the other history.
		s.enforceCacheLimit(s.cacheSlots(), nil, request{Tokens: []int32{1, 2, 3, 4}}, 0, limit)
		if c.limitBytes != limit {
			t.Fatalf("cache limit = %d, want %d", c.limitBytes, limit)
		}
		if c.pagedOutBytes > limit {
			t.Fatalf("retained %d bytes, want at most %d", c.pagedOutBytes, limit)
		}
		if c.pagedOutBytes >= before {
			t.Fatal("limit eviction released no history")
		}
		if len(c.activePath) < 2 || c.activePath[len(c.activePath)-1].endOffset < end {
			t.Fatal("limit eviction discarded the active path")
		}
	})
}

func TestCancelledAdmissionDoesNotTrimHistory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		s := &batchScheduler{r: &Runner{}, slots: []*batchSlot{{cache: c}}}
		before := c.pagedOutBytes
		for _, req := range []queuedRequest{
			request{Ctx: ctx, Responses: make(chan CompletionResponse, 1)},
			&evaluationRequest{ctx: ctx, done: make(chan error, 1)},
			&speechRequest{ctx: ctx, done: make(chan error, 1)},
		} {
			if s.admit(req) {
				t.Fatalf("cancelled %T suppressed periodic maintenance", req)
			}
			if s.memory != nil || s.snapshotTimer != nil || c.pagedOutBytes != before || s.slots[0].busy() {
				t.Fatalf("cancelled %T touched cache retention or acquired a slot", req)
			}
		}
		s.r.Requests = make(chan queuedRequest, 1)
		s.r.Requests <- request{Ctx: ctx, Responses: make(chan CompletionResponse, 1)}
		if s.admitPending() {
			t.Fatal("draining a cancelled request suppressed periodic maintenance")
		}
	})
}
