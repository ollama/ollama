//go:build linux

package server

/*
#ifdef __GLIBC__
#include <malloc.h>
#endif

static int ollama_malloc_trim(void) {
#ifdef __GLIBC__
	return malloc_trim(0);
#else
	return 0;
#endif
}
*/
import "C"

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

// RejuvenateHandler implements in-process Tier 1.5 Soft Rejuvenation (POST /api/rejuvenate).
// It forces Go GC, returns unused Go heap spans to the OS, and invokes glibc malloc_trim(0)
// to release fragmented native heap arenas while keeping loaded model weights resident in RAM.
// A minimum cooldown prevents repeated-call GC/trim DoS.
func (s *Server) RejuvenateHandler(c *gin.Context) {
	now := time.Now().UnixNano()
	prev := lastRejuvenateUnixNano.Load()
	if prev > 0 && time.Duration(now-prev) < rejuvenateCooldown {
		c.JSON(http.StatusTooManyRequests, gin.H{
			"error": "rejuvenation cooldown active",
		})
		return
	}
	if !lastRejuvenateUnixNano.CompareAndSwap(prev, now) {
		c.JSON(http.StatusTooManyRequests, gin.H{
			"error": "rejuvenation already in progress",
		})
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
	trimmed := int(C.ollama_malloc_trim())

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	c.JSON(http.StatusOK, gin.H{
		"status":         "rejuvenated",
		"tier":           "1.5",
		"duration_ms":    elapsedMs,
		"loaded_runners": loadedRunners,
		"malloc_trim":    trimmed,
	})
}
