package mlxrunner

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestParallelContextUsesExplicitNumCtx(t *testing.T) {
	const trained = 1 << 20
	for _, tc := range []struct {
		name string
		auto bool
		want int
	}{
		{"VRAM tier", true, 256 << 10},
		{"explicit", false, 4096},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := Client{softContextLength: 4096, numCtxAuto: tc.auto}
			if got := parallelContextLength(trained, c.parallelContextHint()); got != tc.want {
				t.Errorf("projected context = %d, want %d", got, tc.want)
			}
			if got := c.reportedContextLength(trained); got != 4096 {
				t.Errorf("reported context = %d, want 4096", got)
			}
		})
	}
}

func TestParallelContextLength(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		trained, requested, want int
	}{
		{"unknown model size", 0, 4096, 0},
		{"short model", 8192, 0, 8192},
		{"short requested window", 1 << 20, 4096, 4096},
		{"request exceeds model", 8192, 32768, 8192},
		{"large model default", 1 << 20, 0, 256 << 10},
		{"large requested window", 1 << 20, 512 << 10, 256 << 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := parallelContextLength(tc.trained, tc.requested); got != tc.want {
				t.Fatalf("projected context = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestDefaultParallelism(t *testing.T) {
	const gib = 1 << 30
	for _, tc := range []struct {
		name                        string
		fullContextBytes, available int64
		want                        int
	}{
		{"unknown", 0, 128 * gib, 1},
		{"pressure", 4 * gib, -gib, 1},
		{"tight", 4 * gib, 10 * gib, 1},
		{"two", 4 * gib, 12 * gib, 2},
		{"four", 4 * gib, 20 * gib, 4},
		{"eight", 4 * gib, 36 * gib, 8},
		{"long_context", 16 * gib, 36 * gib, 2},
		{"large_system", 4 * gib, 512 * gib, 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := defaultParallelism(tc.fullContextBytes, tc.available); got != tc.want {
				t.Fatalf("got %d clients, want %d", got, tc.want)
			}
		})
	}
}

func TestParallelismPreservesExplicitSetting(t *testing.T) {
	r := Runner{parallel: 3}
	r.configureParallelism(nil)
	if r.parallel != 3 {
		t.Fatal("explicit parallelism changed")
	}
}

func TestParallelMemoryRejectsUnsupportedBackend(t *testing.T) {
	for _, library := range []string{"ROCm", "Vulkan", "future"} {
		_, err := parallelMemoryHeadroom(discover.MemoryHeadroom{
			GPU: &ml.DeviceInfo{DeviceID: ml.DeviceID{Library: library}},
		})
		if !errors.Is(err, errors.ErrUnsupported) {
			t.Fatalf("%s: expected unsupported budget, got %v", library, err)
		}
	}
}

func TestCUDAParallelHeadroom(t *testing.T) {
	const gib = 1 << 30
	for _, tc := range []struct {
		name     string
		pressure discover.PressureLevel
		reclaim  int64
		bounds   retentionBounds
		want     int
	}{
		{"healthy", discover.PressureNormal, 0, retentionBounds{16 * gib, math.MaxInt64, math.MaxInt64, math.MaxInt64}, 4},
		{"unknown pressure", discover.PressureUnknown, 0, retentionBounds{16 * gib, math.MaxInt64, math.MaxInt64, math.MaxInt64}, 1},
		{"elevated pressure", discover.PressureElevated, 0, retentionBounds{16 * gib, math.MaxInt64, math.MaxInt64, math.MaxInt64}, 1},
		{"reclamation", discover.PressureNormal, 1, retentionBounds{16 * gib, math.MaxInt64, math.MaxInt64, math.MaxInt64}, 1},
		{"commit bound", discover.PressureNormal, 0, retentionBounds{16 * gib, 10 * gib, math.MaxInt64, math.MaxInt64}, 2},
		{"driver bound", discover.PressureNormal, 0, retentionBounds{16 * gib, math.MaxInt64, 8 * gib, math.MaxInt64}, 1},
		{"physical bound", discover.PressureNormal, 0, retentionBounds{11 * gib, math.MaxInt64, math.MaxInt64, math.MaxInt64}, 2},
		{"free target", discover.PressureNormal, 0, retentionBounds{16 * gib, math.MaxInt64, math.MaxInt64, -1}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			memory := retentionObservation{pressure: tc.pressure, reclaimBytes: tc.reclaim, limit: 32 * gib, available: tc.bounds}
			if got := defaultParallelism(3*gib, memory.parallelHeadroom(8*gib)); got != tc.want {
				t.Fatalf("default parallelism = %d, want %d", got, tc.want)
			}
		})
	}
	memory := retentionObservation{
		pressure: discover.PressureNormal, limit: 10 * gib,
		available: retentionBounds{physical: 16 * gib, commit: math.MaxInt64, device: math.MaxInt64, freeTarget: math.MaxInt64},
	}
	if got := memory.parallelHeadroom(8 * gib); got != 2*gib {
		t.Fatalf("native allocation headroom = %d, want 2 GiB", got)
	}
}

func TestAutomaticParallelismUsesMemoryMonitor(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.GPUIsAvailable() {
			t.Skip("GPU device required")
		}
		r := Runner{fullContextBytes: 1}
		monitor, err := newParallelMemoryMonitor()
		if err != nil {
			if !errors.Is(err, errors.ErrUnsupported) {
				t.Fatal(err)
			}
			r.configureParallelism(monitor)
			if r.parallel != 1 {
				t.Fatalf("unsupported memory monitor selected %d slots, want 1: %v", r.parallel, err)
			}
			return
		}
		defer monitor.Close()
		memory, err := monitor.Read()
		if err == nil && memory.Pressure == discover.PressureUnknown {
			memory, err = monitor.Read()
		}
		if err != nil {
			t.Fatal(err)
		}
		headroom, err := parallelMemoryHeadroom(memory)
		if err != nil {
			t.Fatal(err)
		}
		if headroom <= parallelWorkspace+8 {
			t.Skip("automatic parallelism requires healthy memory above the workspace reserve")
		}
		r.configureParallelism(monitor)
		if r.parallel != 8 {
			t.Fatalf("healthy iGPU default = %d, want 8 for a one-byte projected context", r.parallel)
		}
	})
}

func TestMetalParallelMemoryHeadroom(t *testing.T) {
	var limit int
	var available int64
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal device required")
		}
		var err error
		limit, err = mlx.MaxRecommendedWorkingSetSize()
		if err != nil {
			t.Fatal(err)
		}
		monitor, err := newParallelMemoryMonitor()
		if err != nil {
			t.Fatal(err)
		}
		defer monitor.Close()
		observed, err := monitor.Read()
		if err != nil {
			t.Fatal(err)
		}
		if observed.GPU == nil || observed.GPU.RecommendedMemory == nil || *observed.GPU.RecommendedMemory != int64(limit) {
			t.Fatalf("discover recommendation does not match the selected MLX Metal device: %+v, native=%d", observed.GPU, limit)
		}
		available = int64(limit) - int64(mlx.ActiveMemory())
	})
	for _, tc := range []struct {
		name string
		host discover.MemoryHeadroom
		want int64
	}{
		{"resident recommendation", discover.MemoryHeadroom{AvailableRAM: math.MaxInt64, Pressure: discover.PressureNormal}, available},
		{"RAM bound", discover.MemoryHeadroom{AvailableRAM: 1024, Pressure: discover.PressureNormal}, min(1024, available)},
		{"unknown pressure", discover.MemoryHeadroom{AvailableRAM: math.MaxInt64, Pressure: discover.PressureUnknown}, available},
		{"pressure", discover.MemoryHeadroom{AvailableRAM: math.MaxInt64, Pressure: discover.PressureElevated}, 0},
		{"free target", discover.MemoryHeadroom{AvailableRAM: math.MaxInt64, FreeMemoryAboveTarget: new(int64(-1)), Pressure: discover.PressureNormal}, 0},
	} {
		mlxtest.RunSubtest(t, tc.name, func(t *mlxtest.T) {
			tc.host.GPU = &ml.DeviceInfo{Integrated: true, RecommendedMemory: new(int64(limit))}
			got, err := metalParallelHeadroom(tc.host)
			if err != nil || got != tc.want {
				t.Fatalf("headroom=%d err=%v, want %d", got, err, tc.want)
			}
		})
	}
}

func TestModelShapesBudget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := &scoringTestModel{}
		width, bytes := modelShapes(m, nil, 1024)
		// One float32 K/V value per token, two float32 recurrent values,
		// and eight hidden values per token. Allow two live hidden copies.
		// Generation also retains the last full prefill batch.
		const target = 2*1024*2*4 + 5*2*4
		const hidden = 2 * 1024 * 8 * 4
		if width != 8 || bytes != target+hidden {
			t.Fatalf("width=%d bytes=%d, want 8 and %d", width, bytes, target+hidden)
		}
		width, bytes = modelShapes(m, nil, 0)
		if width != 8 || bytes != 0 {
			t.Fatalf("explicit capacity: width=%d bytes=%d, want 8 and 0", width, bytes)
		}
	})
}

func TestModelShapesBudgetIncludesBranchCaptures(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const tokens = 12288
		var generation, scoring int
		for _, mode := range []string{"generation", "scoring"} {
			pc := newRecurrentEnv().pc
			defer pc.close()
			pc.alignPrefill = true
			finishAlignedPrefill(pc.begin(slices.Repeat([]int32{1}, 6000), nil))
			prompt := append(slices.Repeat([]int32{1}, 3000), slices.Repeat([]int32{2}, tokens-3000)...)
			s := pc.begin(prompt, nil)
			if mode == "generation" {
				s.scheduleGenerationSnapshots()
				generation = len(s.pendingSnapshots)
			} else {
				s.schedulePrefillSnapshots(scoreSnapshots(tokens, 5000))
				scoring = len(s.pendingSnapshots)
			}
		}
		if generation != 4 || scoring != 3 {
			t.Fatalf("capture fixture: generation=%d scoring=%d, want 4 and 3", generation, scoring)
		}
		_, projected := modelShapes(&scoringTestModel{}, nil, tokens)
		// The schedule above includes the restored branch point. Limit its
		// recurrent state as well as both live hidden sequences.
		target := int64(2*tokens*2*4 + (2+generation)*2*4)
		hidden := int64(2 * tokens * 8 * 4)
		if projected < target+hidden {
			t.Fatalf("projected bytes=%d, want at least %d for scheduled captures", projected, target+hidden)
		}
	})
}

func TestAutomaticCapacityRetainedHidden(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const tokens = 65536
		_, projected := modelShapes(&scoringTestModel{}, nil, tokens)
		hidden := cache.NewHiddenCache()
		defer hidden.Free()
		hidden.PrepareSnapshots(scoreSnapshots(tokens, 0))
		mlx.DefaultStream().Synchronize()
		before := mlx.ActiveMemory()
		for offset := 0; offset < tokens; offset += prefillChunkSize() {
			mlx.Scoped(func() {
				hidden.Append(mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, prefillChunkSize(), 8), float32(offset+1)))
				mlx.Eval(hidden.State()...)
			})
		}
		mlx.DefaultStream().Synchronize()
		retained := int64(mlx.ActiveMemory() - before)
		t.Logf("projected total request bytes=%d; materialized retained hidden bytes=%d", projected, retained)
		// Captures remain pending during active score prefill, outside the
		// prefix tree where retention can evict them.
		if projected < retained {
			t.Errorf("automatic estimate %d is smaller than retained hidden storage %d", projected, retained)
		}
		hidden.Free()
		mlx.DefaultStream().Synchronize()
		if after := mlx.ActiveMemory(); after > before {
			t.Errorf("hidden captures leaked: before=%d after=%d", before, after)
		}
	})
}
