package mlxrunner

import (
	"testing"

	graphmodel "github.com/ollama/ollama/mlxrunner/model/graph"
)

func TestGraphSchedulerRequestLimit(t *testing.T) {
	for _, parallel := range []int{0, 1, 4} {
		r := &Runner{parallel: parallel, Model: &graphmodel.Model{}}
		s := newBatchScheduler(r)
		if got := len(s.slots); got != 1 {
			t.Fatalf("graph parallel=%d: got %d slots, want 1", parallel, got)
		}
		if r.parallel != parallel {
			t.Fatal("scheduler changed the configured parallelism")
		}
	}
}

func TestNativeSchedulerKeepsParallelism(t *testing.T) {
	for _, parallel := range []int{0, 1, 4} {
		r := &Runner{parallel: parallel}
		s := newBatchScheduler(r)
		if got, want := len(s.slots), max(1, parallel); got != want {
			t.Fatalf("native parallel=%d: got %d slots, want %d", parallel, got, want)
		}
	}
}

func TestPrefillCursorUsesGraphProfiles(t *testing.T) {
	m := &graphPipelineModel{}
	owners := m.NewCaches()
	defer owners[0].Free()
	owners[0].PrepareSnapshots([]int{16})
	p := &prefillCursor{
		r: &Runner{Model: m},
		session: &cacheSession{
			caches: owners, inputs: make([]int32, 20), remaining: make([]int32, 20),
		},
	}
	if got := p.chunkSize(); got != 16 {
		t.Fatalf("graph cursor chunk = %d, want 16", got)
	}
	p.r.Model = nil
	if got := p.chunkSize(); got != 19 {
		t.Fatalf("native cursor chunk = %d, want 19", got)
	}
}

func TestPrefillCursorUsesSnapshotPlan(t *testing.T) {
	p := &prefillCursor{
		r: &Runner{},
		session: &cacheSession{
			inputs: make([]int32, 20), remaining: make([]int32, 20),
			prefill: prefillPlan{5, 12, 19},
		},
	}
	for _, tc := range []struct{ position, want int }{{0, 5}, {5, 7}, {7, 5}} {
		p.position, p.processed = tc.position, tc.position
		if got := p.chunkSize(); got != tc.want {
			t.Fatalf("position %d: chunk = %d, want %d", tc.position, got, tc.want)
		}
	}
}
