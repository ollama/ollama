package mlxthread

import (
	"runtime"
	"testing"

	"golang.org/x/sys/unix"
)

func TestClampUtilizationMin(t *testing.T) {
	type result struct {
		set, get error
		attr     *unix.SchedAttr
	}
	done := make(chan result)
	var before *unix.SchedAttr
	go func() {
		// The clamp stays with this thread, so retire it with the goroutine.
		runtime.LockOSThread()
		var r result
		if before, r.get = unix.SchedGetAttr(0, 0); r.get == nil {
			if r.set = clampUtilizationMin(); r.set == nil {
				r.attr, r.get = unix.SchedGetAttr(0, 0)
			}
		}
		done <- r
	}()
	r := <-done
	// Seccomp profiles and sandboxes may block sched_getattr.
	if r.get != nil {
		t.Skipf("sched_getattr unavailable: %v", r.get)
	}
	if r.set != nil {
		t.Skipf("utilization clamping unavailable: %v", r.set)
	}
	if r.attr.Util_min != maxUtilization {
		t.Errorf("util_min = %d, want %d", r.attr.Util_min, maxUtilization)
	}
	if r.attr.Policy != before.Policy || r.attr.Nice != before.Nice {
		t.Errorf("policy %d nice %d, want them unchanged at %d and %d", r.attr.Policy, r.attr.Nice, before.Policy, before.Nice)
	}
}
