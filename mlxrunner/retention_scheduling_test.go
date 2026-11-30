package mlxrunner

import (
	"context"
	"errors"
	"math"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestSnapshotMaintenanceIdleTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := cacheRetention{timer: time.NewTimer(snapshotCheckInterval)}
		defer s.timer.Stop()
		for elapsed := time.Duration(0); elapsed < snapshotIdleTimeout; elapsed += snapshotCheckInterval {
			retentionCheck := s.checkTimer(false)
			if retentionCheck == nil {
				t.Fatalf("polling stopped after only %v idle", elapsed)
			}
			select {
			case <-retentionCheck:
			case <-time.After(2 * snapshotCheckInterval):
				t.Fatal("retentionCheck timer did not fire during the idle grace period")
			}
			// A completed observation rearms the existing timer.
			s.timer.Reset(snapshotCheckInterval)
		}
		if s.checkTimer(false) != nil {
			t.Fatal("periodic polling continued beyond the idle timeout")
		}
		time.Sleep(2 * snapshotCheckInterval)
		select {
		case <-s.timer.C:
			t.Fatal("idle polling hid the channel but left the timer running")
		default:
		}
	})
}

func TestSnapshotMaintenanceActiveBatchResetsIdleTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := cacheRetention{timer: time.NewTimer(snapshotCheckInterval)}
		defer s.timer.Stop()
		if s.checkTimer(false) == nil {
			t.Fatal("idle grace period did not start")
		}
		time.Sleep(snapshotIdleTimeout - time.Second)
		if s.checkTimer(true) == nil {
			t.Fatal("active batch lost its retentionCheck timer")
		}
		time.Sleep(2 * snapshotIdleTimeout)
		if s.checkTimer(true) == nil {
			t.Fatal("long-running batch lost its retentionCheck timer")
		}
		if s.checkTimer(false) == nil {
			t.Fatal("finishing batch did not start a new idle grace period")
		}
		time.Sleep(snapshotIdleTimeout - time.Second)
		if s.checkTimer(false) == nil {
			t.Fatal("new grace period reused the preceding idle deadline")
		}
		time.Sleep(time.Second)
		if s.checkTimer(false) != nil {
			t.Fatal("new idle grace period did not expire")
		}
	})
}

func TestSnapshotRetentionScheduling(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		monitor, err := newParallelMemoryMonitor()
		if errors.Is(err, errors.ErrUnsupported) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		monitor.Close()
		c := nativeRetentionHistory()
		defer c.close()
		s := &batchScheduler{r: &Runner{parallel: 2}, slots: []*batchSlot{{cache: c}}}
		s.trimSnapshots(nil, -1)
		if s.retention == nil || s.retention.timer == nil || s.r.snapshotLimit() != math.MaxInt64 {
			t.Fatal("first observation did not establish retentionCheck and the new-slot allowance")
		}
		if s.retention != nil {
			defer s.retention.close()
		}
		owner, policy, timer := s.retention, s.retention.policy, s.retention.timer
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
			t.Fatal("retentionCheck timer did not wake the scheduler")
		}
		s.trimSnapshots(nil, -1)
		if s.retention != owner || s.retention.policy != policy || s.retention.timer != timer {
			t.Fatal("retentionCheck replaced the monitor or timer")
		}

		s.retention.idleSince = time.Now().Add(-snapshotIdleTimeout)
		if s.retention.checkTimer(false) != nil {
			t.Fatal("idle monitor kept polling")
		}
		// A native pressure notification can still sample while idle, but must
		// not start another grace period without a new request.
		s.trimSnapshots(nil, -1)
		if s.retention.checkTimer(false) != nil {
			t.Fatal("pressure retentionCheck restarted idle polling")
		}
		s.trimSnapshots(request{}, 0)
		if s.retention.checkTimer(false) == nil {
			t.Fatal("new admission did not restart idle polling")
		}
		if s.retention != owner || s.retention.policy != policy || s.retention.timer != timer {
			t.Fatal("restarting polling replaced the existing observation state")
		}
	})
}

func TestCachelessSchedulerDoesNotInitializeRetention(t *testing.T) {
	s := &batchScheduler{r: &Runner{}, slots: []*batchSlot{{}}}
	s.trimSnapshots(nil, -1)
	s.trimSnapshots(request{}, 0)
	if s.retention != nil {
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
				t.Fatalf("cancelled %T suppressed periodic retentionCheck", req)
			}
			if s.retention != nil || c.pagedOutBytes != before || s.slots[0].busy() {
				t.Fatalf("cancelled %T touched cache retention or acquired a slot", req)
			}
		}
		s.r.Requests = make(chan queuedRequest, 1)
		s.r.Requests <- request{Ctx: ctx, Responses: make(chan CompletionResponse, 1)}
		if s.admitPending() {
			t.Fatal("draining a cancelled request suppressed periodic retentionCheck")
		}
	})
}
