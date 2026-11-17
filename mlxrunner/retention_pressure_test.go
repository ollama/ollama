package mlxrunner

import (
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestSharedRetentionObservation(t *testing.T) {
	const gib = int64(1 << 30)
	for _, tc := range []struct {
		name string
		m    retentionObservation
		want int64
	}{
		{"shared host capacity", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: 16 * gib, RAMLimit: 64 * gib}, nil, 0), 16*gib - 64*gib/20},
		{"shared pools overlap", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: 16 * gib, AvailableCommit: new(24 * gib), RAMLimit: 64 * gib}, &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 8 * gib}, 0), 11 * gib},
		{"commit constrained", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: 16 * gib, AvailableCommit: new(2 * gib), RAMLimit: 64 * gib}, &ml.DeviceMemoryBudget{Limit: 20 * gib}, 0), gib},
		{"over GPU budget", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: 16 * gib, AvailableCommit: new(24 * gib)}, &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 22 * gib}, 0), -3 * gib},
		{"zero budget", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: 16 * gib, AvailableCommit: new(24 * gib)}, &ml.DeviceMemoryBudget{}, 0), -256 << 20},
		{"host reserve", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: gib, AvailableCommit: new(24 * gib), RAMLimit: 64 * gib}, &ml.DeviceMemoryBudget{Limit: 20 * gib}, 0), gib - 64*gib/20},
		{"native free target owns reserve", sharedRetentionObservation(discover.MemoryHeadroom{AvailableRAM: gib, RAMLimit: 64 * gib, FreeMemoryAboveTarget: new(gib)}, nil, 0), gib},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.m.headroom(); got != tc.want {
				t.Fatalf("headroom = %d, want %d", got, tc.want)
			}
		})
	}
}

type recordedRetentionObserver struct {
	observation retentionObservation
	err         error
	following   []retentionObservation
	usage       func() (active, reusable int64)
}

func (o *recordedRetentionObserver) Read() (retentionObservation, error) {
	current := o.observation
	if len(o.following) > 0 {
		o.observation, o.following = o.following[0], o.following[1:]
	}
	return current, o.err
}

func (o *recordedRetentionObserver) Usage() (active, reusable int64) {
	if o.usage != nil {
		return o.usage()
	}
	return int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
}

func TestCUDARetentionUsesObservedPool(t *testing.T) {
	for _, elevated := range []bool{false, true} {
		name := "precheck"
		if elevated {
			name = "eviction loop"
		}
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			c := nativeRetentionHistory()
			defer c.close()
			caches := []*prefixCache{c}
			mlx.ClearCache()
			before := int64(mlx.ActiveMemory())
			host := mlx.NewScope()
			defer host.Close()
			host.Attach(mlx.FromValues(make([]uint8, 1<<20), 1<<20))
			outside := int64(mlx.ActiveMemory()) - before
			if outside < 1<<20 {
				t.Fatal("fixture did not allocate outside-pool storage")
			}
			// The public allocator API combines host and device memory. Model a
			// separate pool by excluding this real allocation from its live count.
			const headroom = 128 << 10
			observer := &recordedRetentionObserver{
				observation: retentionObservation{
					sampledAt: time.Now(), pressure: discover.PressureNormal, limit: before + headroom,
					available: retentionBounds{physical: headroom, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64},
				},
				usage: func() (int64, int64) { return int64(mlx.ActiveMemory()) - outside, 0 },
			}
			if elevated {
				observer.observation.pressure = discover.PressureElevated
			}
			policy := cudaRetention{memory: observer, policy: retentionPolicy{target: before + headroom, lastReclaim: observer.observation.sampledAt}}
			retained := c.pagedOutBytes
			h := retainedHistory{caches: caches}
			policy.trim(h)
			if c.pagedOutBytes != retained || policy.policy.target != before+headroom {
				t.Fatalf("outside-pool allocation changed retention: retained %d -> %d, target=%d, want %d", retained, c.pagedOutBytes, policy.policy.target, before+headroom)
			}
			// A shortfall in the selected pool must still reclaim an old checkpoint.
			observer.observation.available.physical = -1
			observer.observation.sampledAt = observer.observation.sampledAt.Add(time.Second)
			policy.trim(h)
			if c.pagedOutBytes >= retained {
				t.Fatal("selected-pool pressure did not reclaim history")
			}
			if c.minCacheOffset() != 12 {
				t.Fatal("selected-pool pressure discarded executing state")
			}
		})
	}
}

func TestCUDARetentionDoesNotCreditOtherPoolRelease(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		mlx.ClearCache()
		active := int64(mlx.ActiveMemory())
		// This FromValues allocation never enters a GPU operation.
		// Closing its scope leaves reusable bytes outside our selected pool.
		mlx.Scoped(func() { mlx.FromValues(make([]uint8, 1<<20), 1<<20) })
		if mlx.CacheMemory() < 1<<20 || int64(mlx.ActiveMemory()) != active {
			t.Fatal("fixture did not retain reusable outside-pool storage")
		}
		const headroom = 128 << 10
		observer := &recordedRetentionObserver{
			observation: retentionObservation{
				sampledAt: time.Now(), pressure: discover.PressureElevated, limit: math.MaxInt64,
				available: retentionBounds{physical: headroom, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64},
			},
			usage: func() (int64, int64) { return int64(mlx.ActiveMemory()), 0 },
		}
		policy := cudaRetention{memory: observer, policy: retentionPolicy{target: math.MaxInt64, lastReclaim: observer.observation.sampledAt}}
		retained := c.pagedOutBytes
		policy.trim(retainedHistory{caches: []*prefixCache{c}})
		if mlx.CacheMemory() != 0 {
			t.Fatal("trim did not release the outside-pool reusable allocation")
		}
		if policy.policy.target != active+headroom || c.pagedOutBytes != retained {
			t.Fatalf("outside-pool release changed retention: target=%d, want %d; retained %d -> %d", policy.policy.target, active+headroom, retained, c.pagedOutBytes)
		}
	})
}

func TestReclaimColdHistoryCountsSelectedPool(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		before := mlx.ActiveMemory()
		// These fixture snapshots are outside the selected pool. Their actual
		// release must not satisfy a request for bytes from that pool.
		released := reclaimColdHistory([]*prefixCache{c}, nil, 1, nil, false, func() int64 { return 1 << 20 })
		if released != 0 || mlx.ActiveMemory() >= before {
			t.Fatalf("released selected=%d, aggregate=%d; want only aggregate release", released, before-mlx.ActiveMemory())
		}
		if len(c.activePath) != 2 || c.minCacheOffset() != 12 {
			t.Fatal("reclamation stopped on an outside-pool release or discarded the frontier")
		}
	})
}

func TestPressurePolicyPreservesExecutingHistory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		observer := &recordedRetentionObserver{observation: sharedRetentionObservation(discover.MemoryHeadroom{Pressure: discover.PressureCritical}, nil, 0)}
		s := &cudaRetention{memory: observer}
		before := mlx.ActiveMemory()
		mlx.ResetPeakMemory()
		s.trim(retainedHistory{caches: []*prefixCache{c}, working: int64(c.liveBytes())})
		if mlx.PeakMemory() > before || c.limitBytes != math.MaxInt64 {
			t.Fatal("pressure eviction allocated or enabled copying per-cache merges")
		}
		if c.activePath[len(c.activePath)-1].endOffset != 12 || c.minCacheOffset() != 12 {
			t.Fatal("low-memory policy discarded executing history")
		}
		input := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		if session := c.beginScore(input, nil); len(session.remaining) != 0 {
			t.Fatal("surviving executing history cannot be reused")
		}
		values := c.caches[0].State()[0].Floats()
		for i, token := range input {
			if values[i*8] != float32(token) {
				t.Fatalf("token %d changed during pressure eviction", i)
			}
		}
		s.trim(retainedHistory{caches: []*prefixCache{c}, idle: []*prefixCache{c}, working: int64(c.liveBytes())})
		if len(c.root.children) != 0 || c.minCacheOffset() != 0 || mlx.CacheMemory() != 0 {
			t.Fatal("idle history or allocator cache survived sustained low memory")
		}
	})
}

func TestPressureObservationFailureBoundsGrowth(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		c.limitBytes = math.MaxInt64
		s := &cudaRetention{memory: &recordedRetentionObserver{err: errors.New("budget unavailable")}}
		before := mlx.ActiveMemory()
		mlx.ResetPeakMemory()
		if limit := s.trim(retainedHistory{caches: []*prefixCache{c}}); limit != math.MaxInt64 {
			t.Fatal("CUDA observation failure enabled copying merges in new slots")
		}
		if c.limitBytes != math.MaxInt64 || mlx.CacheMemory() != 0 || mlx.PeakMemory() > before {
			t.Fatal("observation failure allocated or retained unused allocator buffers")
		}
		if c.minCacheOffset() != 12 {
			t.Fatal("observation failure discarded executing state")
		}
		s.trim(retainedHistory{caches: []*prefixCache{c}, idle: []*prefixCache{c}})
		if len(c.root.children) != 0 || c.minCacheOffset() != 0 {
			t.Fatal("observation failure retained idle history")
		}
	})
}

func TestCUDARetentionPendingConsumers(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		var outputs []*mlx.Array
		var expected [][]float32
		for _, layer := range c.caches {
			for _, state := range layer.State() {
				want := mlx.Contiguous(state, false).Floats()
				for i := range want {
					want[i]++
				}
				expected = append(expected, want)
				outputs = append(outputs, mlx.Add(state, mlx.FromValue(float32(1))))
			}
		}
		mlx.AsyncEval(outputs...)
		r := &cudaRetention{memory: &recordedRetentionObserver{observation: retentionObservation{pressure: discover.PressureCritical}}}
		r.trim(retainedHistory{caches: []*prefixCache{c}, idle: []*prefixCache{c}})
		if c.minCacheOffset() != 0 || c.pagedOutBytes != 0 {
			t.Fatal("critical pressure did not discard idle history")
		}
		for i, output := range outputs {
			if got := output.Floats(); !slices.Equal(got, expected[i]) {
				t.Fatalf("submitted consumer %d changed during eviction: got %v, want %v", i, got, expected[i])
			}
		}
	})
}

func TestCUDARetentionUpdatesIdleCopyReserve(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		makeHistory := func(count int) *prefixCache {
			c := newPrefixCache([]cache.Cache{cache.NewKVCache()})
			c.ensureRoot()
			tokens := make([]int32, count)
			for i := range tokens {
				tokens[i] = int32(i + 1)
			}
			feedNativeRetention(c, tokens)
			n := c.advancePath(c.root, c.key(effectiveKeyTokens(tokens, nil)), count)
			c.pageOut(n)
			return c
		}
		before := mlx.ActiveMemory()
		large := makeHistory(1024)
		defer large.close()
		largeBytes := int64(mlx.ActiveMemory() - before)
		small := makeHistory(4)
		defer small.close()
		large.activePath[1].lastUsed = time.Unix(1, 0)
		small.activePath[1].lastUsed = time.Unix(2, 0)
		mlx.ClearCache()
		m := sharedRetentionObservation(discover.MemoryHeadroom{
			SampledAt: time.Now(), Pressure: discover.PressureNormal,
			AvailableRAM:          int64(large.liveBytes()) + pendingHistoryBytes([]*prefixCache{small}),
			FreeMemoryAboveTarget: new(int64),
		}, nil, math.MaxInt64)
		r := &cudaRetention{memory: &recordedRetentionObserver{observation: m}}
		caches := []*prefixCache{large, small}
		r.trim(retainedHistory{caches: caches, idle: caches, workspace: largeBytes + 1})
		if large.minCacheOffset() != 0 || small.minCacheOffset() != 4 {
			t.Fatalf("copy reserve did not follow eviction: large=%d small=%d", large.minCacheOffset(), small.minCacheOffset())
		}
		session := small.beginScore([]int32{1, 2, 3, 4}, nil)
		defer session.close()
		if len(session.remaining) != 0 {
			t.Fatal("surviving history was not reusable")
		}
	})
}

func TestCUDARetentionPrefersIncomingHistory(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		matching, cold := nativeRetentionHistory(), nativeRetentionHistory()
		defer matching.close()
		defer cold.close()
		preferred := make(map[*trieNode]int)
		for _, n := range matching.activePath {
			preferred[n] = 12
			n.lastUsed = time.Unix(1, 0)
		}
		for _, n := range cold.activePath {
			n.lastUsed = time.Unix(2, 0)
		}
		mlx.ClearCache()
		m := sharedRetentionObservation(discover.MemoryHeadroom{
			SampledAt: time.Now(), Pressure: discover.PressureElevated,
			AvailableRAM: 8 << 30, ReclaimBytes: cold.activePath[1].snapshotBytes(),
		}, nil, math.MaxInt64)
		r := &cudaRetention{memory: &recordedRetentionObserver{observation: m}, policy: retentionPolicy{target: math.MaxInt64}}
		matchingLength, coldLength := len(matching.activePath), len(cold.activePath)
		r.trim(retainedHistory{caches: []*prefixCache{matching, cold}, matchingHistory: func() map[*trieNode]int { return preferred }, admitting: true})
		if len(matching.activePath) != matchingLength || len(cold.activePath) >= coldLength {
			t.Fatal("incoming match lost to a newer cold checkpoint")
		}
	})
}

func TestRetentionPressureRecovery(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	healthy := sharedRetentionObservation(discover.MemoryHeadroom{SampledAt: now, AvailableRAM: 16 * gib, AvailableCommit: new(20 * gib), Pressure: discover.PressureNormal}, &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 8 * gib}, 19*gib)
	var p retentionPolicy
	target, grow := p.update(healthy, 8*gib, 8*gib, 0, gib, now)
	if grow || target != 16*gib {
		t.Fatalf("initial observation: target=%d grow=%v", target, grow)
	}
	healthy.sampledAt = now.Add(100 * time.Millisecond)
	if _, grow := p.update(healthy, 8*gib, 8*gib, 0, gib, healthy.sampledAt); grow {
		t.Fatal("admissions bypassed recovery interval")
	}
	healthy.sampledAt = now.Add(time.Second)
	if _, grow := p.update(healthy, 8*gib, 8*gib, 0, gib, healthy.sampledAt); !grow {
		t.Fatal("sustained healthy memory did not permit growth")
	}
	low := healthy
	low.pressure, low.sampledAt = discover.PressureCritical, now.Add(2*time.Second)
	if target, grow := p.update(low, 8*gib, 8*gib, 0, gib, now.Add(2*time.Second)); target != 1 || grow {
		t.Fatal("low memory must reclaim optional history")
	}
	neutral := healthy
	neutral.pressure, neutral.sampledAt = discover.PressureUnknown, now.Add(3*time.Second)
	if target, grow := p.update(neutral, 8*gib, 8*gib, 0, gib, now.Add(3*time.Second)); target != 1 || grow {
		t.Fatal("intermediate memory state allowed growth")
	}
	healthy.sampledAt = now.Add(4 * time.Second)
	if _, grow := p.update(healthy, 8*gib, 8*gib, 0, gib, healthy.sampledAt); grow {
		t.Fatal("one recovery sample permitted growth")
	}
	healthy.sampledAt = now.Add(5 * time.Second)
	if _, grow := p.update(healthy, 8*gib, 8*gib, 0, gib, healthy.sampledAt); !grow {
		t.Fatal("recovery did not restore growth")
	}
}

func TestRetentionWaitsForReleaseAccounting(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	m := sharedRetentionObservation(discover.MemoryHeadroom{SampledAt: now, AvailableRAM: 20 * gib, AvailableCommit: new(20 * gib)}, &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 20 * gib}, 19*gib)
	var p retentionPolicy
	target, _ := p.update(m, 8*gib, 8*gib, 0, gib, now)
	if target != 6*gib {
		t.Fatalf("initial target = %d, want %d", target, 6*gib)
	}
	p.settleUntil = now.Add(2 * time.Second)
	if got, _ := p.update(m, target, target, 0, gib, now.Add(time.Second)); got != target {
		t.Fatalf("unchanged observation charged release twice: %d", got)
	}
	m.available.device -= gib
	if got, _ := p.update(m, target, target, 0, gib, now.Add(time.Second)); got != 3*gib {
		t.Fatalf("worsening pressure must use current absolute capacity: got %d, want %d", got, 3*gib)
	}
	if got, _ := p.update(m, 5*gib, 5*gib, 0, gib, now.Add(3*time.Second)); got != 2*gib {
		t.Fatal("fresh sustained pressure did not contract after settling")
	}
}

func TestRetentionIndependentConstraintsAfterRelease(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	for _, constraint := range []string{"commit", "device", "workspace"} {
		t.Run(constraint, func(t *testing.T) {
			m := sharedRetentionObservation(discover.MemoryHeadroom{
				SampledAt: now, RAMLimit: 20 * gib, AvailableRAM: 2 * gib,
				Pressure: discover.PressureElevated,
			}, nil, math.MaxInt64)
			reserve := gib
			switch constraint {
			case "commit":
				m.available.commit = 2 * gib
			case "device":
				m.available.device = 2 * gib
			case "workspace":
				m.available.commit = 2 * gib
			}
			p := retentionPolicy{target: 10 * gib}
			if target, _ := p.update(m, 7*gib, 5*gib, 0, reserve, now); target != 6*gib {
				t.Fatalf("initial target = %d, want %d", target, 6*gib)
			}
			p.settleUntil = now.Add(2 * time.Second)
			m.sampledAt = now.Add(time.Second)
			want := 5 * gib
			switch constraint {
			case "commit":
				m.available.commit = gib
			case "device":
				m.available.device = gib
			case "workspace":
				reserve += gib
				want = 4 * gib
			}
			if target, _ := p.update(m, 5*gib, 5*gib, 0, reserve, m.sampledAt); target != want {
				t.Fatalf("worsening %s hidden by unchanged RAM: target = %d, want %d", constraint, target, want)
			}
		})
	}
}

func TestRetentionBackingPoolCredit(t *testing.T) {
	const gib = int64(1 << 30)
	for _, tc := range []struct {
		name     string
		reusable int64
		wantFree int64
	}{
		{"returned to OS", 0, gib},
		{"still in allocator", 2 * gib, -gib},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := retentionObservation{available: retentionBounds{
				physical: -gib, commit: 0, device: gib, freeTarget: -gib,
			}}
			creditReleasedMemory(&m, 4*gib, 2*gib, tc.reusable)
			if m.available.physical != gib || m.available.freeTarget != tc.wantFree {
				t.Fatalf("release credited the wrong storage: %+v", m.available)
			}
			if m.available.commit != 0 || m.available.device != gib || m.headroom() != 0 {
				t.Fatalf("release concealed an independent constraint: %+v", m.available)
			}
		})
	}
}

func TestRetentionAccountsForPendingAllocationGrowth(t *testing.T) {
	for _, constraint := range []string{"physical", "commit", "device", "freeTarget"} {
		t.Run(constraint, func(t *testing.T) {
			m := retentionObservation{
				sampledAt: time.Unix(100, 0), pressure: discover.PressureNormal, limit: math.MaxInt64,
				available: retentionBounds{physical: 1000, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64},
			}
			switch constraint {
			case "physical":
				m.available.physical = 50
			case "commit":
				m.available.commit = 50
			case "device":
				m.available.device = 50
			case "freeTarget":
				m.available.freeTarget = 25
			}
			p := retentionPolicy{target: 1000}
			got, _ := p.update(m, 100, 150, 0, 0, m.sampledAt)
			want := int64(150)
			if constraint == "freeTarget" {
				want = 125
			}
			if got != want {
				t.Fatalf("%s target after pending allocations = %d, want %d", constraint, got, want)
			}
			if p.observed != m.available {
				t.Fatalf("native growth changed raw pressure baseline: %+v", p.observed)
			}
		})
	}
}

func TestRetentionWithoutHostConstraints(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	// A backing-pool observation need not contain host RAM or host pressure.
	// The observer has already applied the safety margin appropriate to it.
	m := retentionObservation{
		sampledAt: now, pressure: discover.PressureNormal, limit: 8 * gib,
		available: retentionBounds{physical: 2 * gib, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64},
	}
	var p retentionPolicy
	if target, _ := p.update(m, 3*gib, 2*gib, 0, gib, now); target != 4*gib {
		t.Fatalf("pool-only target = %d, want %d", target, 4*gib)
	}
	// Neither a decision nor its release credit may mutate the raw sample.
	if m.available.physical != 2*gib || p.observed.physical != gib || p.observed.freeTarget != math.MaxInt64 {
		t.Fatalf("release changed raw constraints: sample=%+v observed=%+v", m.available, p.observed)
	}
	p.settleUntil = now.Add(2 * time.Second)
	if target, _ := p.update(m, 2*gib, 2*gib, 0, gib, now.Add(time.Second)); target != 4*gib {
		t.Fatalf("disappearing credit became fresh pressure: target=%d", target)
	}
}

func TestRetentionCreditSaturates(t *testing.T) {
	for _, freeTarget := range []int64{math.MaxInt64 - 5, math.MaxInt64} {
		m := retentionObservation{available: retentionBounds{
			physical: math.MaxInt64 - 10, commit: math.MaxInt64,
			device: math.MaxInt64, freeTarget: freeTarget,
		}}
		creditReleasedMemory(&m, 20, 0, 0)
		if m.available.physical != math.MaxInt64 || m.available.freeTarget != math.MaxInt64 {
			t.Fatalf("release overflowed headroom: %+v", m.available)
		}
		b := m.bounds(100)
		if b.physical != math.MaxInt64-100 || b.commit != math.MaxInt64 || b.device != math.MaxInt64 || b.freeTarget != math.MaxInt64 {
			t.Fatalf("reserve changed an absent constraint: %+v", b)
		}
	}
}

func TestSharedRetentionObservationOwnsValues(t *testing.T) {
	const gib = int64(1 << 30)
	host := discover.MemoryHeadroom{AvailableRAM: 8 * gib, AvailableCommit: new(6 * gib), FreeMemoryAboveTarget: new(-gib)}
	device := &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 10 * gib}
	m := sharedRetentionObservation(host, device, 19*gib)
	*host.AvailableCommit, *host.FreeMemoryAboveTarget, device.Used = 0, 0, 20*gib
	if m.available.physical != 8*gib || m.available.commit != 5*gib || m.available.device != 9*gib || m.available.freeTarget != -gib {
		t.Fatalf("source mutation changed a sampled constraint: %+v", m.available)
	}
}

func TestRetentionReleaseCreditExpiresWhenCountersCatchUp(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	m := sharedRetentionObservation(discover.MemoryHeadroom{
		SampledAt: now, AvailableRAM: 6 * gib, FreeMemoryAboveTarget: new(-gib),
		Pressure: discover.PressureElevated,
	}, nil, math.MaxInt64)
	p := retentionPolicy{target: 10 * gib}
	if got, _ := p.update(m, 6*gib, 5*gib, 0, 3*gib, now); got != 9*gib {
		t.Fatalf("target after release = %d, want %d", got, 9*gib)
	}
	p.settleUntil = now.Add(2 * time.Second)
	// Both counters now include the release. A later deficit must not reuse
	// the credit from that earlier decision, even inside the settling window.
	m.available.physical, m.available.freeTarget = 7*gib, 0
	m.sampledAt = now.Add(time.Millisecond)
	if got, _ := p.update(m, 5*gib, 5*gib, 0, 3*gib, m.sampledAt); got != 9*gib {
		t.Fatalf("improving counters changed target to %d", got)
	}
	m.available.physical, m.available.freeTarget = 6*gib, -gib
	m.sampledAt = now.Add(2 * time.Millisecond)
	if got, _ := p.update(m, 5*gib, 5*gib, 0, 3*gib, m.sampledAt); got != 4*gib {
		t.Fatalf("old release concealed a fresh deficit: target = %d, want %d", got, 4*gib)
	}
}

func TestRetentionReleaseCreditDoesNotBecomePressure(t *testing.T) {
	const gib = int64(1 << 30)
	now := time.Unix(100, 0)
	for _, tc := range []struct {
		name        string
		observation retentionObservation
		before      int64
		active      int64
		reserve     int64
		want        int64
	}{
		{
			name: "Mac free target catches up after release",
			observation: sharedRetentionObservation(discover.MemoryHeadroom{
				AvailableRAM: 6 * gib, FreeMemoryAboveTarget: new(-gib),
			}, nil, 0),
			before: 6 * gib, active: 5 * gib, reserve: 3 * gib, want: 9 * gib,
		},
		{
			name: "Linux available RAM catches up after release",
			observation: sharedRetentionObservation(discover.MemoryHeadroom{
				RAMLimit: 20 * gib, AvailableRAM: 2 * gib,
			}, nil, 0),
			before: 9 * gib, active: 8 * gib, reserve: gib, want: 9 * gib,
		},
		{
			name: "Windows commitment overlaps available RAM",
			observation: sharedRetentionObservation(discover.MemoryHeadroom{
				RAMLimit: 20 * gib, AvailableRAM: 2 * gib, AvailableCommit: new(3 * gib),
			}, nil, 0),
			before: 9 * gib, active: 8 * gib, reserve: gib, want: 9 * gib,
		},
		{
			name: "Windows GPU budget overlaps available RAM",
			observation: sharedRetentionObservation(discover.MemoryHeadroom{
				RAMLimit: 20 * gib, AvailableRAM: 2 * gib,
			}, &ml.DeviceMemoryBudget{Limit: 20 * gib, Used: 17 * gib}, 0),
			before: 9 * gib, active: 8 * gib, reserve: gib, want: 9 * gib,
		},
		{
			name: "RAM credit cannot cover exhausted commitment",
			observation: sharedRetentionObservation(discover.MemoryHeadroom{
				RAMLimit: 20 * gib, AvailableRAM: 2 * gib, AvailableCommit: new(gib),
			}, nil, 0),
			before: 9 * gib, active: 8 * gib, reserve: gib, want: 7 * gib,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := tc.observation
			raw.sampledAt, raw.pressure, raw.limit = now, discover.PressureElevated, math.MaxInt64
			policy := retentionPolicy{target: 10 * gib}
			if got, _ := policy.update(raw, tc.before, tc.active, 0, tc.reserve, now); got != tc.want {
				t.Fatalf("target after release = %d, want %d", got, tc.want)
			}
			policy.settleUntil = now.Add(2 * time.Second)
			for _, elapsed := range []time.Duration{time.Millisecond, time.Second} {
				raw.sampledAt = now.Add(elapsed)
				if got, _ := policy.update(raw, tc.active, tc.active, 0, tc.reserve, raw.sampledAt); got != tc.want {
					t.Fatalf("unchanged OS observation after %s: target = %d, want %d", elapsed, got, tc.want)
				}
			}
		})
	}
}

func TestQualitativePressureSurvivesPoolResample(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		mlx.ClearCache()
		now := time.Now()
		observation := sharedRetentionObservation(discover.MemoryHeadroom{SampledAt: now, AvailableRAM: 8 << 30, RAMLimit: 16 << 30, FreeMemoryAboveTarget: new(int64(1 << 30)), Pressure: discover.PressureElevated}, nil, math.MaxInt64)
		quiet := observation
		quiet.pressure = discover.PressureNormal
		observer := &recordedRetentionObserver{observation: observation, following: []retentionObservation{quiet}}
		s := &cudaRetention{memory: observer, policy: retentionPolicy{target: 8 << 30}}
		before := len(c.activePath)
		s.trim(retainedHistory{caches: []*prefixCache{c}})
		if len(observer.following) != 0 || len(c.activePath) != before-1 {
			t.Fatalf("pressure was lost during the pool re-read: path=%d, before=%d", len(c.activePath), before)
		}
		if mlx.CacheMemory() != 0 {
			t.Fatal("qualitative eviction left the released memory in the allocator cache")
		}
		// Another admission at the same sample time must not discard another
		// checkpoint just because the qualitative state remains elevated.
		observer.observation = observation
		s.trim(retainedHistory{caches: []*prefixCache{c}, admitting: true})
		if len(c.activePath) != before-1 {
			t.Fatal("admission repeated qualitative eviction without a fresh maintenance interval")
		}
	})
}

func TestPressureRereadDoesNotDoubleReclaim(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		mlx.ClearCache()
		checkpoint := c.activePath[1].snapshotBytes()
		if checkpoint == 0 {
			t.Fatal("fixture needs independently owned cold history")
		}
		observation := sharedRetentionObservation(discover.MemoryHeadroom{
			SampledAt: time.Now(), AvailableRAM: 8 << 30, RAMLimit: 16 << 30,
			FreeMemoryAboveTarget: new(int64(1 << 30)),
			ReclaimBytes:          checkpoint, Pressure: discover.PressureElevated,
		}, nil, math.MaxInt64)
		// A compression estimate and then a paging estimate can describe the
		// same pages during the allocator-clear re-read in one maintenance pass.
		observer := &recordedRetentionObserver{observation: observation, following: []retentionObservation{observation}}
		s := &cudaRetention{memory: observer, policy: retentionPolicy{target: 8 << 30}}
		before := len(c.activePath)
		s.trim(retainedHistory{caches: []*prefixCache{c}})
		if len(observer.following) != 0 {
			t.Fatal("fixture did not exercise the allocator-clear re-read")
		}
		if got, want := len(c.activePath), before-1; got != want {
			t.Fatalf("retained path length = %d, want %d after one checkpoint of pressure", got, want)
		}
	})
}

func TestPressureAllocatorReleaseWaitsForOSAccounting(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer func() {
			c.close()
			mlx.ClearCache()
		}()
		mlx.ClearCache()
		mlx.Scoped(func() { mlx.Eval(mlx.Zeros(mlx.DTypeFloat32, 1<<18)) })
		mlx.DefaultStream().Synchronize()
		pool := int64(mlx.CacheMemory())
		if pool == 0 {
			t.Fatal("fixture did not retain unused allocator storage")
		}
		observer := &recordedRetentionObserver{observation: sharedRetentionObservation(discover.MemoryHeadroom{
			SampledAt: time.Now(), AvailableRAM: 1 << 30, RAMLimit: 16 << 30,
			ReclaimBytes: pool, Pressure: discover.PressureElevated,
		}, nil, math.MaxInt64)}
		s := &cudaRetention{memory: observer, policy: retentionPolicy{target: 8 << 30}}
		before := len(c.activePath)
		s.trim(retainedHistory{caches: []*prefixCache{c}, workspace: pool / 2})
		if mlx.CacheMemory() != 0 || len(c.activePath) != before {
			t.Fatal("unused allocator storage should cover pressure without evicting history")
		}
		if s.policy.settleUntil.IsZero() {
			t.Fatal("allocator-only release did not wait for OS accounting")
		}
		observer.observation.reclaimBytes = 0
		observer.observation.sampledAt = observer.observation.sampledAt.Add(time.Millisecond)
		s.trim(retainedHistory{caches: []*prefixCache{c}, workspace: pool / 2, admitting: true})
		if len(c.activePath) != before {
			t.Fatal("unchanged OS counters discarded history after the allocator covered the shortfall")
		}
	})
}

func TestPressureFeedbackThenQualitativeReadDoesNotReclaimAgain(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		mlx.ClearCache()
		now := time.Now()
		observation := sharedRetentionObservation(discover.MemoryHeadroom{
			SampledAt: now, AvailableRAM: 8 << 30, RAMLimit: 16 << 30,
			ReclaimBytes: c.activePath[1].snapshotBytes(), Pressure: discover.PressureElevated,
		}, nil, math.MaxInt64)
		following := observation
		following.reclaimBytes = 0
		observer := &recordedRetentionObserver{observation: observation, following: []retentionObservation{following}}
		s := &cudaRetention{memory: observer, policy: retentionPolicy{target: 8 << 30}}
		s.trim(retainedHistory{caches: []*prefixCache{c}})
		before := len(c.activePath)
		observer.observation.sampledAt = now.Add(time.Millisecond)
		s.trim(retainedHistory{caches: []*prefixCache{c}, admitting: true})
		if got := len(c.activePath); got != before {
			t.Fatalf("qualitative follow-up repeated recent quantified reclamation: path = %d, want %d", got, before)
		}
		observer.observation.sampledAt = now.Add(time.Second)
		s.trim(retainedHistory{caches: []*prefixCache{c}})
		if got := len(c.activePath); got != before-1 {
			t.Fatalf("sustained qualitative pressure no longer reclaims history: path = %d, want %d", got, before-1)
		}
	})
}
