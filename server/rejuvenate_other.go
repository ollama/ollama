//go:build !linux

package server

import (
	"net/http"
	"runtime"
	"runtime/debug"
	"sync/atomic"
	"time"

	"github.com/gin-gonic/gin"
)

var (
	lastRejuvenateUnixNano atomic.Int64
	rejuvenateCooldown     = 10 * time.Second
)

// RejuvenateHandler performs in-process Go heap compaction while keeping loaded
// model weights resident in RAM (non-Linux fallback without glibc malloc_trim).
func (s *Server) RejuvenateHandler(c *gin.Context) {
	now := time.Now().UnixNano()
	prev := lastRejuvenateUnixNano.Load()
	if prev > 0 && time.Duration(now-prev) < rejuvenateCooldown {
		c.JSON(http.StatusTooManyRequests, gin.H{"error": "rejuvenation cooldown active"})
		return
	}
	if !lastRejuvenateUnixNano.CompareAndSwap(prev, now) {
		c.JSON(http.StatusTooManyRequests, gin.H{"error": "rejuvenation already in progress"})
		return
	}

	start := time.Now()
	loadedRunners := 0
	if s.sched != nil {
		s.sched.loadedMu.Lock()
		loadedRunners = len(s.sched.loaded)
		s.sched.loadedMu.Unlock()
	}

	runtime.GC()
	debug.FreeOSMemory()

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	c.JSON(http.StatusOK, gin.H{
		"status":         "rejuvenated",
		"tier":           "1.5",
		"duration_ms":    elapsedMs,
		"loaded_runners": loadedRunners,
		"malloc_trim":    0,
	})
}
