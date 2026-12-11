package mlxrunner

import (
	"bytes"
	"context"
	"log/slog"
	"math"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCachePolicy(t *testing.T) {
	for _, tt := range []struct {
		name, policy, size, ttl string
		age                     time.Duration
		diskTTL                 time.Duration
		limit                   int64
		percent                 int64
		disabled, invalid       bool
	}{
		{name: "default", age: checkpointIdleAge},
		{name: "balanced", policy: "balanced", age: checkpointIdleAge},
		{name: "lean", policy: "lean"},
		{name: "warm", policy: "warm", age: -1},
		{name: "limit", size: "123456", age: checkpointIdleAge, limit: 123456},
		{name: "unit suffix", size: "20GiB", age: checkpointIdleAge, limit: 20 << 30},
		{name: "percent", size: "25%", age: checkpointIdleAge, percent: 25},
		{name: "full disk", size: "100%", age: checkpointIdleAge, percent: 100},
		{name: "zero percent", size: "0%", disabled: true, age: checkpointIdleAge},
		{name: "negative percent", size: "-1%", invalid: true},
		{name: "excess percent", size: "101%", invalid: true},
		{name: "fractional percent", size: "2.5%", invalid: true},
		{name: "missing percent", size: "%", invalid: true},
		{name: "overflow percent", size: "18446744073709551616%", invalid: true},
		{name: "ttl", ttl: "2h", age: checkpointIdleAge, diskTTL: 2 * time.Hour},
		{name: "zero ttl", ttl: "0", invalid: true},
		{name: "negative ttl", ttl: "-24h", invalid: true},
		{name: "invalid ttl", ttl: "yesterday", invalid: true},
		{name: "disabled", size: "0", disabled: true, age: checkpointIdleAge},
		{name: "disabled with ttl", size: "0", disabled: true, age: checkpointIdleAge, ttl: "2h", diskTTL: 2 * time.Hour},
		{name: "negative", size: "-1", invalid: true},
		{name: "invalid size", size: "lots", invalid: true},
		{name: "overflow", size: "9223372036854775808", invalid: true},
		{name: "invalid policy", policy: "other", invalid: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("OLLAMA_KV_CACHE_DIR", dir)
			t.Setenv("OLLAMA_KV_CACHE_POLICY", tt.policy)
			t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", tt.size)
			t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", tt.ttl)
			p, enabled, err := loadCachePolicy()
			if (err != nil) != tt.invalid || enabled != (!tt.disabled && !tt.invalid) {
				t.Fatalf("enabled=%v, error=%v", enabled, err)
			}
			wantTTL := tt.diskTTL
			if wantTTL == 0 {
				wantTTL = checkpointDiskTTL
			}
			if !tt.invalid && (p.diskTTL != wantTTL || p.dir != dir || p.idleAge != tt.age || p.diskLimit != tt.limit || p.diskPercent != tt.percent) {
				t.Fatalf("unexpected policy: %+v", p)
			}
		})
	}
}

func TestCacheDiskBudget(t *testing.T) {
	for _, tt := range []struct {
		name                  string
		total, limit, percent int64
		want                  int64
	}{
		{"default", 1000, 0, 0, 100},
		{"bytes", 1000, 200, 0, 200},
		{"percent", 1000, 0, 25, 250},
		{"rounding", 199, 0, 10, 19},
		{"small filesystem", 10*cacheMinDiskSize - 1, 0, 0, cacheMinDiskSize - 1},
		{"minimum filesystem", 10 * cacheMinDiskSize, 0, 0, cacheMinDiskSize},
		{"large filesystem", math.MaxInt64, 0, 0, math.MaxInt64 / 10},
		{"full large filesystem", math.MaxInt64, 0, 100, math.MaxInt64},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := cachePolicy{diskLimit: tt.limit, diskPercent: tt.percent}
			if got := p.diskBudget(tt.total); got != tt.want {
				t.Fatalf("disk budget = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestCheckpointMinimumDiskSize(t *testing.T) {
	for _, size := range []string{"0", "0%", "1", "1GB", strconv.FormatInt(cacheMinDiskSize-1, 10), "1GiB", "10%"} {
		t.Run(size, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("OLLAMA_KV_CACHE_DIR", dir)
			t.Setenv("OLLAMA_KV_CACHE_POLICY", "balanced")
			t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", size)
			t.Setenv("OLLAMA_KV_CACHE_DISK_TTL", "")
			var log bytes.Buffer
			old := slog.Default()
			slog.SetDefault(slog.New(slog.NewTextHandler(&log, nil)))
			t.Cleanup(func() { slog.SetDefault(old) })
			total, _, err := cacheDiskSpace(dir)
			if err != nil {
				t.Fatal(err)
			}
			want := cacheMinDiskSize
			if size == "10%" {
				want = total / 10
			}
			p := newRunnerCheckpoints(nil)
			wantEnabled := (size == "1GiB" || size == "10%") && want >= cacheMinDiskSize
			if (p != nil) != wantEnabled {
				t.Fatalf("paging enabled=%v, want %v: %s", p != nil, wantEnabled, log.String())
			}
			wantWarning := !wantEnabled && size != "0" && size != "0%"
			if got := strings.Contains(log.String(), "too little space to enable disk paging"); got != wantWarning {
				t.Fatalf("minimum-size warning=%v, want %v: %s", got, wantWarning, log.String())
			}
			if p != nil {
				if p.diskLimit != want {
					t.Fatalf("startup limit=%d, want %d", p.diskLimit, want)
				}
				p.close()
			}
		})
	}
}

func TestCheckpointRetentionPolicies(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, policy := range []string{"balanced", "lean", "warm"} {
		t.Run(policy, func(t *testing.T) {
			t.Setenv("OLLAMA_KV_CACHE_DIR", t.TempDir())
			t.Setenv("OLLAMA_KV_CACHE_POLICY", policy)
			t.Setenv("OLLAMA_KV_CACHE_DISK_SIZE", "1GiB")
			total, _, err := cacheDiskSpace(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r := &Runner{checkpoints: newRunnerCheckpoints(cacheManifest)}
					if r.checkpoints == nil {
						t.Fatal("policy disabled persistence")
					}
					defer r.checkpoints.close()
					r.checkpoints.completed(s)
					d := r.checkpoints.open(c)
					if d == nil || d.store.limit != cacheMinDiskSize || d.store.reserve != total/20 {
						t.Fatal("configured capacity or independent free-space reserve was lost")
					}
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
					mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
					if got := c.minCacheOffset(); (got == 0) != (policy == "lean") {
						t.Fatalf("policy %s retained %d tokens after saving", policy, got)
					}
					if policy != "lean" {
						r.checkpoints.current(c).used = time.Now().Add(-2 * checkpointIdleAge)
						mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
						if got := c.minCacheOffset(); (got == 0) != (policy == "balanced") {
							t.Fatalf("policy %s retained %d aged tokens", policy, got)
						}
					}
					mlx.DefaultStream().Synchronize()
					if policy == "warm" && r.checkpoints.reclaimSaved([]*prefixCache{c}, []*prefixCache{c}, nil, 1) <= 0 {
						t.Fatal("warm policy prevented pressure reclamation")
					}
					if c.minCacheOffset() != 0 || len(d.saved) != 1 {
						t.Fatal("reclamation lost the disk checkpoint or retained idle RAM")
					}
				})
			})
		})
	}
}
