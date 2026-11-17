package mlxrunner

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
)

// CUDA reserves room for other applications and changes between observations.
// These are conservative policy choices, not OS guarantees or measured workspace;
// the scheduler reserves its measured forward workspace separately.
const (
	// Keep at least 1 GiB of shared RAM when the OS provides no free-memory target.
	cudaSharedRAMReserve = 1 << 30
	// Keep 1 GiB of commit headroom for allocations outside the retained cache.
	cudaCommitReserve = 1 << 30
	// Keep at least 256 MiB below a GPU residency budget or physical VRAM limit.
	cudaDeviceReserve = 256 << 20
	// Reserve one twentieth (5%) of capacity or budget when larger than its floor.
	cudaReserveDivisor = 20

	// Require healthy observations spanning one second before growing history.
	cudaRecoveryDelay = time.Second
	// Allow two seconds for OS counters to reflect releases. Worsening constraints
	// still reduce the target immediately; this only suppresses repeated reactions.
	cudaAccountingDelay = 2 * time.Second
	// With pressure but no byte estimate, attempt cold-history reclamation at most
	// once per second so frequent admissions do not accelerate eviction.
	cudaReclaimInterval = time.Second
)

type retentionMonitor struct {
	// Borrowed from the batch memory owner; this adapter only translates budgets.
	memory *discover.MemoryMonitor
}

// Only allocator state requires the MLX thread. OS/driver observations and
// selected-device validation are owned by discover, without calling MLX.
func (m *retentionMonitor) Read() (retentionObservation, error) {
	limit, err := mlx.MemoryLimit()
	if err != nil {
		return retentionObservation{}, err
	}
	host, err := readGPUMemory(m.memory)
	if err != nil {
		return retentionObservation{}, err
	}
	return allocationObservation(host, int64(limit))
}

// Integrated GPUs share RAM with host allocations, so both contribute to usage.
func (m *retentionMonitor) Usage() (active, reusable int64) {
	return int64(mlx.ActiveMemory()), int64(mlx.CacheMemory())
}

// retentionObservation describes the single memory pool backing MLX arrays.
// The observer selects pressure and reclamation signals that releasing those
// arrays can relieve. Host paging, for example, is relevant to shared RAM but
// does not by itself request eviction of arrays in discrete VRAM.
type retentionObservation struct {
	sampledAt    time.Time
	pressure     discover.PressureLevel
	reclaimBytes int64
	limit        int64
	available    retentionBounds // After OS/driver safety margins, before workspace.
}

func (m retentionObservation) headroom() int64 {
	return min(m.available.physical, m.available.commit, m.available.device)
}

// Keep independent constraints separate until deciding a target. A minimum
// alone can hide worsening commitment or GPU budgets behind unchanged RAM.
type retentionBounds struct {
	// physical is additional capacity in the backing pool (shared RAM today).
	// commit and device are independent allocation constraints on that pool.
	// freeTarget is its signed margin above an OS immediate-free-memory target.
	// Optional constraints use MaxInt64 when absent; zero is a real limit.
	physical, commit, device, freeTarget int64
}

func (m retentionObservation) bounds(reserve int64) retentionBounds {
	b := m.available
	b.physical -= reserve
	if b.commit != math.MaxInt64 {
		b.commit -= reserve
	}
	if b.device != math.MaxInt64 {
		b.device -= reserve
	}
	return b
}

func (m retentionObservation) capacity(reserve int64) int64 {
	b := m.bounds(reserve)
	capacity := min(b.physical, b.commit, b.device)
	if b.freeTarget < 0 {
		capacity = min(capacity, b.freeTarget)
	}
	return capacity
}

func (b retentionBounds) worsened(previous retentionBounds) bool {
	return b.physical < previous.physical || b.commit < previous.commit || b.device < previous.device || b.freeTarget < previous.freeTarget
}

type retentionObserver interface {
	Read() (retentionObservation, error)
	// Usage returns live allocator bytes in the same memory pool as Read.
	// Call on the MLX thread, including after eviction; do not cache these values.
	// Implementations must qualify their counters before enabling retention.
	Usage() (active, reusable int64)
}

type retentionPolicy struct {
	target       int64
	observed     retentionBounds // Raw constraints, without credit for our own releases.
	healthySince time.Time
	settleUntil  time.Time
	lastReclaim  time.Time
}

func (p *retentionPolicy) update(m retentionObservation, before, active, reusable, reserve int64, now time.Time) (int64, bool) {
	observed := m.bounds(reserve)
	// Released storage can satisfy this decision before OS counters catch up.
	// Only raw observations are comparable when checking subsequent pressure.
	creditReleasedMemory(&m, before, active, reusable)
	headroom := m.headroom()
	capacity := m.capacity(reserve)
	healthy := m.pressure == discover.PressureNormal && headroom > reserve && !m.sampledAt.IsZero() && m.available.freeTarget >= 0
	if !healthy {
		p.healthySince = time.Time{}
	} else if p.healthySince.IsZero() || m.sampledAt.Before(p.healthySince) {
		p.healthySince = m.sampledAt
	}
	grow := healthy && m.sampledAt.Sub(p.healthySince) >= cudaRecoveryDelay && !now.Before(p.settleUntil)
	// The native limit already includes its own safety margin.
	target := max(1, min(m.limit-reserve, active+capacity))
	if m.pressure == discover.PressureCritical {
		target = 1
	} else if p.target != 0 {
		if now.Before(p.settleUntil) && !observed.worsened(p.observed) {
			// OS accounting can lag eviction. Unchanged or improving constraints
			// need no second response. If any constraint worsens, use its current
			// absolute limit: we cannot distinguish fresh pressure from lag.
			target = max(1, min(m.limit-reserve, p.target))
		} else if !grow {
			target = min(target, p.target)
		}
	} else if !healthy {
		target = max(1, min(target, active))
	} else {
		// Keep the existing aggregate allowance while learning workspace and
		// waiting for a second healthy observation.
		target = min(target, active+maxPagedOutBytes)
	}
	p.target, p.observed = target, observed
	return target, grow
}

// cudaRetention uses allocator usage and OS budgets for one backing pool.
// Its observer supplies both; host releases cannot repay a VRAM shortfall.
type cudaRetention struct {
	memory retentionObserver
	policy retentionPolicy
}

func (c *cudaRetention) trim(h retainedHistory) int64 {
	caches, idle, preferred := h.caches, h.idle, h.preferredHistory()
	workspace, working, admitting := h.workspace, h.working, h.admitting
	m, err := c.memory.Read()
	quantified := m.reclaimBytes > 0
	active, reusable := c.memory.Usage()
	storageBefore := active + reusable
	activeBytes := func() int64 {
		active, _ := c.memory.Usage()
		return active
	}
	reserve := workspace + working
	// The global target owns eviction. Per-cache merges can allocate copies.
	setHistoryLimit(caches, math.MaxInt64)
	now := time.Now()
	if err == nil {
		policy := c.policy
		active, reusable = c.memory.Usage()
		target, _ := policy.update(m, storageBefore, active, reusable, reserve+idleCopyBytes(idle), now)
		if m.pressure < discover.PressureElevated && m.reclaimBytes == 0 && activeBytes()+pendingHistoryBytes(caches) <= target {
			c.policy = policy
			return math.MaxInt64
		}
	}
	// Submitted consumers may still own these buffers. Follow the common
	// retention path's synchronization contract before releasing any storage.
	mlx.DefaultStream().Synchronize()
	if err == nil && (m.pressure >= discover.PressureElevated || m.headroom() < reserve+idleCopyBytes(idle)) {
		// CUDA's pool can reserve memory even when MLX's buffer cache is empty.
		// Release it before deciding which reusable history must be discarded.
		mlx.ClearCache()
		active, reusable = c.memory.Usage()
		released := max(0, storageBefore-active-reusable)
		if released == 0 {
			// CUDA may return pool allocations that CacheMemory does not count.
			// Re-sample those; retain feedback already received in this cycle.
			feedback, pressure := m.reclaimBytes, m.pressure
			m, err = c.memory.Read()
			active, reusable = c.memory.Usage()
			storageBefore = active + reusable
			// Compression and paging estimates can describe the same pages.
			// Keep the strongest request within this maintenance pass.
			m.reclaimBytes = max(feedback, m.reclaimBytes)
			m.pressure = max(m.pressure, pressure)
			quantified = m.reclaimBytes > 0
		}
		m.reclaimBytes = max(0, m.reclaimBytes-released)
	}
	if err != nil {
		c.policy = retentionPolicy{}
		// Unknown headroom must not trigger allocation-heavy checkpoint merges.
		// Keep executing state, but discard optional history without copying.
		for evictColdHistory(caches, idle, preferred, false) {
		}
		mlx.ClearCache()
		slog.Debug("adaptive history observation failed", "error", err)
		return math.MaxInt64
	}
	before := activeBytes()
	if m.reclaimBytes > 0 {
		reclaimColdHistory(caches, idle, m.reclaimBytes, preferred, false, activeBytes)
	} else if !quantified && m.pressure == discover.PressureElevated && m.headroom() >= reserve+idleCopyBytes(idle) && m.available.freeTarget >= 0 && m.sampledAt.Sub(c.policy.lastReclaim) >= cudaReclaimInterval {
		// A bounded fallback for real pressure without a byte estimate. The
		// maintenance interval prevents admissions from accelerating eviction.
		reclaimColdHistory(caches, idle, 1, preferred, false, activeBytes)
		c.policy.lastReclaim = m.sampledAt
	}
	active, reusable = c.memory.Usage()
	// Recompute the idle copy reserve as frontiers disappear, using the same
	// observation, allocator baseline and pre-decision policy each time.
	// Otherwise the first, larger reserve would pin an unnecessarily low target.
	policy := c.policy
	var grow bool
	target := trimHistoryToTarget(caches, idle, preferred, func(idleBytes int64) (limit int64, exceeded, soft bool) {
		c.policy = policy
		target, grew := c.policy.update(m, storageBefore, active, reusable, reserve+idleBytes, now)
		grow = grew
		return target, activeBytes()+pendingHistoryBytes(caches) > target, false
	})
	after, reusable := c.memory.Usage()
	if after < before || storageBefore > after+reusable {
		c.policy.settleUntil = now.Add(cudaAccountingDelay)
		c.policy.lastReclaim = m.sampledAt
	}
	slog.Log(context.Background(), logutil.LevelTrace, "MLX cache memory",
		"before_admission", admitting, "physical_headroom", m.available.physical,
		"commit_headroom", m.available.commit, "device_headroom", m.available.device,
		"pressure", m.pressure, "reclaim_bytes", m.reclaimBytes,
		"headroom", m.headroom(), "limit", m.limit, "workspace", workspace,
		"target", target, "active_before", before, "active_after", after, "growth", grow)
	return math.MaxInt64
}

// Apply releases to the observation that preceded them. OS counters can lag
// on an immediate re-read; charging that shortfall twice would discard
// the active frontier unnecessarily. Reusable buffers can satisfy allocations
// but only returned storage relieves the OS's immediate-free-memory deficit.
func creditReleasedMemory(m *retentionObservation, before, active, reusable int64) {
	// Synchronizing may finish allocations as well as releases. A negative
	// delta must reduce sampled headroom instead of being credited as reuse.
	m.available.physical += min(before-active, math.MaxInt64-max(0, m.available.physical))
	if m.available.freeTarget != math.MaxInt64 {
		m.available.freeTarget += min(before-active-reusable, math.MaxInt64-max(0, m.available.freeTarget))
	}
	// New native storage also consumes independent budgets. Released storage
	// receives no such credit until their own counters confirm it was returned.
	growth := max(0, active+reusable-before)
	if m.available.commit != math.MaxInt64 {
		m.available.commit -= growth
	}
	if m.available.device != math.MaxInt64 {
		m.available.device -= growth
	}
}

// Only pressure on the pool backing GPU arrays can be relieved by evicting
// those arrays. In particular, host paging must not drive discrete VRAM eviction.
func allocationObservation(memory discover.MemoryHeadroom, limit int64) (retentionObservation, error) {
	device := memory.GPU
	if device == nil {
		return retentionObservation{}, fmt.Errorf("GPU memory observation unavailable")
	}
	if device.Integrated {
		return sharedRetentionObservation(memory, device.MemoryBudget, limit), nil
	}
	if device.TotalMemory == 0 {
		return retentionObservation{}, fmt.Errorf("discrete GPU physical memory unavailable")
	}
	observation := retentionObservation{
		sampledAt: memory.SampledAt, pressure: discover.PressureNormal, limit: limit,
		available: retentionBounds{
			physical: int64(device.FreeMemory) - max(cudaDeviceReserve, int64(device.TotalMemory)/cudaReserveDivisor),
			commit:   math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64,
		},
	}
	if device.MemoryBudget != nil {
		budget := device.MemoryBudget
		observation.available.device = budget.Limit - budget.Used - max(cudaDeviceReserve, budget.Limit/cudaReserveDivisor)
	}
	return observation, nil
}

// sharedRetentionObservation translates host and driver facts for a single
// integrated GPU. All constraints apply to the same shared allocations, so they
// overlap rather than add. A discrete GPU needs its own translation from VRAM
// telemetry; host pressure and host commitment cannot be used unchanged there.
func sharedRetentionObservation(host discover.MemoryHeadroom, device *ml.DeviceMemoryBudget, limit int64) retentionObservation {
	// Leave room for other processes and driver-budget movement between samples.
	// These safety margins are separate from the runner's measured workspace.
	b := retentionBounds{physical: host.AvailableRAM, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64}
	if host.FreeMemoryAboveTarget == nil {
		b.physical -= max(cudaSharedRAMReserve, host.RAMLimit/cudaReserveDivisor)
	} else {
		b.freeTarget = *host.FreeMemoryAboveTarget
	}
	if host.AvailableCommit != nil {
		b.commit = *host.AvailableCommit - cudaCommitReserve
	}
	if device != nil {
		b.device = device.Limit - device.Used - max(cudaDeviceReserve, device.Limit/cudaReserveDivisor)
	}
	return retentionObservation{
		sampledAt: host.SampledAt, pressure: host.Pressure, reclaimBytes: host.ReclaimBytes,
		limit: limit, available: b,
	}
}

func cudaParallelHeadroom(memory discover.MemoryHeadroom) (int64, error) {
	limit, err := mlx.MemoryLimit()
	if err != nil {
		return 0, err
	}
	observation, err := allocationObservation(memory, int64(limit))
	if err != nil {
		return 0, err
	}
	return observation.parallelHeadroom(int64(mlx.ActiveMemory())), nil
}

func (m retentionObservation) parallelHeadroom(active int64) int64 {
	if m.pressure != discover.PressureNormal || m.reclaimBytes > 0 {
		return 0
	}
	return min(m.limit-active, m.capacity(0))
}
