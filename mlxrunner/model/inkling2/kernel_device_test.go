package inkling2

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestMetalTensorOpsFallback(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		if mlx.HasMetalTensorOps() {
			t.Skip("requires a backend without Metal tensor ops")
		}
		// These shapes qualify on a Metal 4 driver. An older driver must
		// return to the native model path before constructing the shader.
		q := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 16, 128)
		k := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 16, 128)
		table := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 16, 16)
		sink := mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 16, 1)
		if relativePositionAttentionBF16Probabilities(q, k, k, table, sink, 0, 16, 0.125) != nil {
			t.Fatal("selected MPP attention")
		}
	})
}

// The device ladders keep the stock path where M2 can reject a pipeline when
// it is evaluated, keep the separate products M4 Pro measured faster, and
// otherwise follow the measured tunings.
func TestKernelDeviceTuning(t *testing.T) {
	t.Run("block_residual_mix", func(t *testing.T) {
		// Decode and 16 tokens, each plain then normalized.
		for arch, want := range map[string][4]bool{
			"applegpu_g14d": {false, false, true, false},
			"applegpu_g14s": {true, false, true, false},
			"applegpu_g15d": {true, true, true, true},
			"applegpu_g16s": {true, true, true, true},
			"applegpu_g17s": {true, true, true, true},
			"applegpu_g17d": {true, true, true, true},
			"sm_90":         {false, false, false, false},
		} {
			got := [4]bool{
				blockResidualMixRuns(1, false, arch), blockResidualMixRuns(1, true, arch),
				blockResidualMixRuns(16, false, arch), blockResidualMixRuns(16, true, arch),
			}
			if got != want {
				t.Errorf("%s: %v, want %v", arch, got, want)
			}
		}
	})
	t.Run("loop_controller", func(t *testing.T) {
		type controller struct {
			down    [2]int  // values per threadgroup at 16 and 17 rows
			spread  [2]bool // 16 and 17 rows
			grouped [2]bool // 8 and 16 rows
		}
		for arch, want := range map[string]controller{
			"applegpu_g14d": {[2]int{0, 0}, [2]bool{true, false}, [2]bool{true, true}},
			"applegpu_g14s": {[2]int{0, 0}, [2]bool{false, false}, [2]bool{true, true}},
			"applegpu_g15d": {[2]int{1, 4}, [2]bool{true, false}, [2]bool{true, true}},
			"applegpu_g16s": {[2]int{0, 0}, [2]bool{false, false}, [2]bool{true, false}},
			"applegpu_g17s": {[2]int{4, 4}, [2]bool{false, false}, [2]bool{true, true}},
			"applegpu_g17d": {[2]int{1, 4}, [2]bool{true, false}, [2]bool{true, true}},
		} {
			down16, _ := loopControllerDownConfig(arch, 16)
			down17, _ := loopControllerDownConfig(arch, 17)
			got := controller{
				[2]int{down16, down17},
				[2]bool{spreadControllers(arch, 16), spreadControllers(arch, 17)},
				[2]bool{groupedShortMatmulRuns(8, arch), groupedShortMatmulRuns(16, arch)},
			}
			if got != want {
				t.Errorf("%s: %+v, want %+v", arch, got, want)
			}
		}
	})
	t.Run("short_gather", func(t *testing.T) {
		for _, tc := range []struct {
			arch     string
			mode     string
			rows     int
			perRoute bool
			want     shortGatherTuning
			ok       bool
		}{
			{"applegpu_g14d", "nvfp4", 1, false, shortGatherTuning{4, 2, 1, false}, true},
			{"applegpu_g14s", "mxfp8", 1, true, shortGatherTuning{}, false},
			{"applegpu_g14d", "nvfp4", 2, false, shortGatherTuning{4, 2, 2, false}, true},
			{"applegpu_g15d", "nvfp4", 1, false, shortGatherTuning{4, 2, 1, false}, true},
			{"applegpu_g16s", "nvfp4", 8, false, shortGatherTuning{4, 2, 4, false}, true},
			{"applegpu_g16s", "nvfp4", 8, true, shortGatherTuning{4, 4, 4, false}, true},
			{"applegpu_g16s", "mxfp8", 16, true, shortGatherTuning{4, 2, 8, false}, true},
			{"applegpu_g17s", "nvfp4", 1, false, shortGatherTuning{2, 2, 1, true}, true},
			{"applegpu_g17s", "nvfp4", 8, false, shortGatherTuning{4, 4, 4, true}, true},
			{"applegpu_g17s", "nvfp4", 2, true, shortGatherTuning{2, 4, 2, true}, true},
			{"applegpu_g17d", "nvfp4", 8, true, shortGatherTuning{4, 4, 4, true}, true},
			{"applegpu_g17d", "mxfp8", 3, false, shortGatherTuning{4, 2, 3, false}, true},
		} {
			got, ok := tuneShortGather(tc.mode, tc.rows, tc.perRoute, tc.arch)
			if got != tc.want || ok != tc.ok {
				t.Errorf("%s %s rows %d per route %t: %+v %t, want %+v %t", tc.arch, tc.mode, tc.rows, tc.perRoute, got, ok, tc.want, tc.ok)
			}
		}
	})
	t.Run("head_plan", func(t *testing.T) {
		for _, tc := range []struct {
			arch string
			rows int
			want string
		}{
			{"applegpu_g17s", 1, "scalar"},
			{"applegpu_g17s", 4, "scalar"},
			{"applegpu_g17s", 5, "gemm"},
			{"applegpu_g17s", 8, "gemm"},
			{"applegpu_g15d", 8, "gemm"},
			{"applegpu_g16s", 1, "lane"},
			{"applegpu_g16s", 8, "lane"},
			{"applegpu_g14d", 1, "lane"},
			{"applegpu_g14d", 2, "lane"},
			{"applegpu_g14d", 3, ""},
			{"applegpu_g14d", 8, "gemm"},
			// A CUDA or unknown architecture falls to the M2 plan, but a plan
			// must exist for decode rows or the head declines at load.
			{"sm_90", 1, "lane"},
			{"sm_90", 4, ""},
			{"sm_90", 8, "gemm"},
			// Past 8 rows (batched verification and drafts) every GPU takes
			// the GEMM, up to the two-stage head's bound.
			{"applegpu_g17s", 9, "gemm"},
			{"applegpu_g17s", 32, "gemm"},
			{"applegpu_g16s", 16, "gemm"},
			{"applegpu_g14d", 28, "gemm"},
			{"applegpu_g17s", 0, ""},
			{"applegpu_g17s", 33, ""},
		} {
			if got := headPlan(tc.rows, tc.arch); got != tc.want {
				t.Errorf("%s rows %d: %q, want %q", tc.arch, tc.rows, got, tc.want)
			}
		}
	})
	t.Run("relative_prologue", func(t *testing.T) {
		type config struct {
			groups, split int
			wide          bool
		}
		for _, tc := range []struct {
			arch  string
			pairs int
			want  config
		}{
			{"applegpu_g14d", 24, config{8, 8, true}},
			{"applegpu_g14d", 384, config{4, 4, true}},
			{"applegpu_g14d", 2048, config{16, 1, true}},
			{"applegpu_g17d", 24, config{8, 8, false}},
			{"applegpu_g17d", 1536, config{8, 2, false}},
			{"applegpu_g17d", 4096, config{8, 1, false}},
			{"applegpu_g17s", 96, config{8, 8, false}},
			{"applegpu_g17s", 384, config{8, 4, false}},
			{"applegpu_g18p", 24, config{4, 4, false}},
			{"applegpu_g18p", 96, config{2, 2, false}},
			{"applegpu_g18p", 192, config{8, 1, false}},
			{"applegpu_g16x", 192, config{8, 4, false}},
			{"sm_90", 2048, config{8, 1, false}},
		} {
			groups, split, wide := relativePrologueConfig(tc.pairs, tc.arch)
			if got := (config{groups, split, wide}); got != tc.want {
				t.Errorf("%s pairs %d: %+v, want %+v", tc.arch, tc.pairs, got, tc.want)
			}
		}
	})

	t.Run("relative_prefill_tile_rows", func(t *testing.T) {
		for _, tc := range []struct {
			arch         string
			keys, window int
			want         int
		}{
			{"applegpu_g14d", 8192, 8192, 16},
			{"applegpu_g17d", 8192, 8192, 16},
			{"applegpu_g17d", 24576, 24576, 32},
			{"applegpu_g17s", 8192, 8192, 32},
			{"applegpu_g17s", 2048, 1024, 16},
			{"applegpu_g18g", 2048, 1024, 32},
			{"applegpu_g18p", 8192, 8192, 16},
			{"applegpu_g18p", 16384, 16384, 32},
			{"sm_90", 8192, 8192, 16},
		} {
			if got := relativePrefillTileRows(tc.keys, tc.window, tc.arch); got != tc.want {
				t.Errorf("%s keys %d window %d: %d rows, want %d", tc.arch, tc.keys, tc.window, got, tc.want)
			}
		}
	})
	t.Run("relative_inline_bias", func(t *testing.T) {
		for _, tc := range []struct {
			arch       string
			keys, span int
			want       bool
		}{
			{"applegpu_g17s", 2048, 2048, true},
			{"applegpu_g17s", 8192, 8192, true},
			{"applegpu_g17s", 16384, 16384, false},
			{"applegpu_g17d", 8192, 8192, true},
			{"applegpu_g16s", 2048, 2048, true},
			{"applegpu_g18g", 8192, 8192, false},
			{"applegpu_g17s", 4096, 1024, true},
			{"applegpu_g14d", 2048, 2048, false},
			{"applegpu_g14d", 4096, 1024, false},
			{"sm_90", 2048, 2048, false},
		} {
			got := relativeInlineBiasRuns(tc.keys, tc.span, tc.arch)
			// The core needs Metal tensor ops; without them every span declines.
			if got != tc.want && !(tc.want && !mlx.HasMetalTensorOps()) {
				t.Errorf("%s keys %d span %d: %t, want %t", tc.arch, tc.keys, tc.span, got, tc.want)
			}
		}
	})
	t.Run("grouped_kernel", func(t *testing.T) {
		for arch, want := range map[string]bool{
			"applegpu_g14d": true,
			"applegpu_g10d": true,
			"applegpu_g15d": false,
			"applegpu_g17s": false,
			"sm_90":         false,
		} {
			if got := groupedKernelRuns(arch); got != want {
				t.Errorf("%s: %t, want %t", arch, got, want)
			}
		}
	})
}
