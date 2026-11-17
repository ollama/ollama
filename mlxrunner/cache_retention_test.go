package mlxrunner

import (
	"errors"
	"math"
	"testing"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCacheRetentionDisabledStaysDisabled(t *testing.T) {
	owner := &cacheRetention{}
	s := &batchScheduler{r: &Runner{parallel: 2}, retention: owner, slots: []*batchSlot{{cache: &prefixCache{}}}}
	for _, incoming := range []queuedRequest{nil, request{}, nil} {
		s.trimSnapshots(incoming, 0)
		if s.retention != owner || owner.enabled() || owner.monitor != nil || owner.checkTimer(false) != nil || owner.pressureChanges() != nil {
			t.Fatal("disabled retention reopened resources")
		}
	}
	if s.r.snapshotLimit() != maxPagedOutBytes/2 {
		t.Fatal("disabled retention changed the fixed history allowance")
	}
	for _, memory := range []*cacheRetention{nil, owner} {
		calls := 0
		memory.measureWorkspace(func() { calls++ })
		if calls != 1 {
			t.Fatal("disabled measurement skipped the batch step")
		}
		memory.close()
		memory.close()
	}
}

func TestCacheRetentionMetalFallbackKeepsPolling(t *testing.T) {
	// Discovery rejects this identity before touching native resources. Exercise
	// repeated construction failures without replacing discovery with a mock.
	owner := &cacheRetention{device: ml.DeviceID{Library: "unsupported"}}
	policy := &metalRetention{memory: owner, parallel: 2}
	owner.policy = policy
	defer owner.close()
	for range 2 {
		if got := owner.trim(retainedHistory{}); got != maxPagedOutBytes/2 {
			t.Fatalf("fallback allowance = %d", got)
		}
		if !owner.enabled() || owner.policy != policy || owner.monitor != nil || owner.checkTimer(false) == nil {
			t.Fatal("construction failure disabled fallback or maintenance")
		}
	}
	calls := 0
	owner.measureWorkspace(func() { calls++ })
	if calls != 1 || owner.workspace != 0 {
		t.Fatal("fallback changed workspace measurement or skipped the batch")
	}
	owner.close()
	if owner.enabled() || owner.checkTimer(false) != nil || owner.pressureChanges() != nil {
		t.Fatal("closed owner kept maintenance alive")
	}
}

func TestCacheRetentionMetalDiscoveryRecovers(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal device required")
		}
		owner := newCacheRetention(2)
		defer owner.close()
		device, policy := owner.device, owner.policy
		if !owner.enabled() || owner.monitor != nil {
			t.Fatal("Metal should open discovery on the first trim")
		}
		owner.device.ID = "invalid"
		if got := owner.trim(retainedHistory{}); got != maxPagedOutBytes/2 {
			t.Fatalf("construction failure allowance = %d", got)
		}
		timer := owner.timer
		owner.device = device
		if got := owner.trim(retainedHistory{}); got != math.MaxInt64 {
			t.Fatalf("recovered allowance = %d", got)
		}
		if owner.monitor == nil || owner.policy != policy || owner.timer != timer {
			t.Fatal("recovery failed or replaced policy/timer state")
		}
	})
}

func TestCacheRetentionWorkspaceMeasurement(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		monitor, err := newParallelMemoryMonitor()
		if errors.Is(err, errors.ErrUnsupported) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatal(err)
		}
		owner := &cacheRetention{monitor: monitor}
		defer owner.close()
		mlx.Scoped(func() {
			var values *mlx.Array
			owner.measureWorkspace(func() {
				values = mlx.Zeros(mlx.DTypeFloat32, 8192)
				mlx.Eval(values)
			})
			if owner.workspace < int64(values.NumBytes()) {
				t.Fatalf("workspace %d does not cover %d-byte allocation", owner.workspace, values.NumBytes())
			}
		})
		peak := owner.workspace
		owner.measureWorkspace(func() {})
		if owner.workspace != peak {
			t.Fatal("a smaller step lowered the workspace reserve")
		}
		owner.close()
		if owner.monitor != nil || owner.pressureChanges() != nil {
			t.Fatal("close retained native observation resources")
		}
	})
}
