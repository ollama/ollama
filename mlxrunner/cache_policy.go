package mlxrunner

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
)

// Cache policy controls optional conversation history, never an executing
// request's working state. Presets change how long saved idle state stays in
// RAM; all share background writes, disk limits and pressure-driven eviction.
const (
	// Automatic disk capacity is 10% of free space plus existing KV files.
	// Counting existing files keeps the allowance stable as the cache fills.
	// All builds and models share this allowance. Independently leave
	// 5% (at least 1 GiB) free; a configured capacity never bypasses that reserve.
	cacheDiskShare   = 10
	cacheFreeShare   = 20
	cacheMinimumFree = int64(1 << 30)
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
	dir       string
	diskTTL   time.Duration
	diskLimit int64         // zero selects automatic sizing; disabled is handled before opening
	idleAge   time.Duration // negative retains saved idle RAM until pressure
}

func loadCachePolicy() (cachePolicy, bool, error) {
	p := cachePolicy{dir: envconfig.KvCacheDir(), idleAge: checkpointIdleAge, diskTTL: checkpointDiskTTL}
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
	if value != "" {
		n, err := format.ParseBytes(value)
		if err != nil || n < 0 {
			return p, false, fmt.Errorf("disk-cache size must be a nonnegative size, e.g. 20GiB or a byte count")
		}
		if n == 0 {
			return p, false, nil
		}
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
	return p, true, nil
}

func cacheDiskBudget(total, free, used int64) int64 {
	// Sparse files can have a logical size larger than the filesystem. Clamp
	// before adding so they cannot inflate the budget or overflow the sum.
	return (free + min(used, total-free)) / cacheDiskShare
}
