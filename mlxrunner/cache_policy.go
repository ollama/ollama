package mlxrunner

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
)

// Cache policy controls optional conversation history, never an executing
// request's working state. Presets change how long saved idle state stays in
// RAM; all share background writes, disk limits and pressure-driven eviction.
const (
	// All builds and models share a limit based on total filesystem capacity.
	cacheDiskPercent = 10
	// Evict older checkpoints or refuse writes that would cross this reserve.
	// A configured disk limit never bypasses it.
	cacheMinFreePercent = 5
	// At runner startup, disable disk paging if its limit is below 1 GiB.
	cacheMinDiskSize = int64(1 << 30)
	// Expire unused disk checkpoints independently of model keep_alive and RAM policy.
	checkpointDiskTTL      = 24 * time.Hour
	checkpointReapInterval = 5 * time.Minute
	// Bound the in-memory index and work spent decoding checkpoint metadata.
	maxCheckpointFiles    = 512
	maxCheckpointMetadata = 64 << 20
	maxCheckpointTokens   = 1 << 20
	// Balanced returns saved idle RAM after this interval, independently of
	// model keep_alive. Lean releases it immediately; warm waits for pressure.
	checkpointIdleAge = 5 * time.Minute
	// Wait for a pause in the conversation before rewriting its full checkpoint.
	// Continuing turns replace their pending save; other conversations keep
	// theirs while their snapshots remain resident. Shutdown and urgent pressure bypass
	// this delay; an abrupt exit can require reprocessing the unsaved tail.
	checkpointWriteDelay = 30 * time.Second
	// Retry a nonblocking cross-process file lock while honoring cancellation.
	checkpointLockInterval = 10 * time.Millisecond
	// Opening a busy store may delay persistence, never indefinitely block load.
	checkpointOpenTimeout = 5 * time.Second
	// Leave time for runner cleanup within the parent's graceful-stop deadline.
	checkpointShutdownTimeout = 4 * time.Second
	// Only urgent pressure may wait briefly for an already queued write.
	checkpointPressureTimeout = 100 * time.Millisecond
)

type cachePolicy struct {
	dir         string
	diskTTL     time.Duration
	diskLimit   int64         // zero selects percentage sizing; disabled is handled before opening
	diskPercent int64         // zero selects the default percentage
	idleAge     time.Duration // negative retains saved idle RAM until pressure
}

func loadCachePolicy() (cachePolicy, bool, error) {
	p := cachePolicy{dir: envconfig.KvCacheDir(), idleAge: checkpointIdleAge, diskTTL: checkpointDiskTTL}
	enabled := true
	switch envconfig.KvCachePolicy() {
	case "", "balanced":
	case "lean":
		p.idleAge = 0
	case "warm":
		p.idleAge = -1
	default:
		return p, false, fmt.Errorf("cache policy must be balanced, lean or warm")
	}
	value := envconfig.KvCacheDiskSize()
	if percent, ok := strings.CutSuffix(value, "%"); ok {
		n, err := strconv.ParseUint(percent, 10, 7)
		if err != nil || n > 100 {
			return p, false, fmt.Errorf("disk-cache percentage must be a whole number from 0%% to 100%%")
		}
		enabled = n > 0
		p.diskPercent = int64(n)
	} else if value != "" {
		n, err := format.ParseBytes(value)
		if err != nil || n < 0 {
			return p, false, fmt.Errorf("disk-cache size must be nonnegative bytes, a size such as 20GiB, or a percentage such as 10%%")
		}
		enabled = n > 0
		p.diskLimit = n
	}
	if value := envconfig.KvCacheDiskTTL(); value != "" {
		ttl, err := time.ParseDuration(value)
		if err != nil || ttl <= 0 {
			return p, false, fmt.Errorf("disk-cache TTL must be a positive duration, e.g. 24h")
		}
		p.diskTTL = ttl
	}
	if p.dir == "" {
		base, err := os.UserCacheDir()
		if err != nil {
			return p, false, err
		}
		p.dir = filepath.Join(base, "ollama", "kv-v1")
	}
	return p, enabled, nil
}

func (p cachePolicy) diskBudget(total int64) int64 {
	if p.diskLimit > 0 {
		return p.diskLimit
	}
	percent := p.diskPercent
	if percent == 0 {
		percent = cacheDiskPercent
	}
	return diskPercentage(total, percent)
}

func diskPercentage(total, percent int64) int64 {
	// Divide before multiplying so large filesystem sizes cannot overflow.
	return total/100*percent + total%100*percent/100
}
