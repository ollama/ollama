package mlxrunner

import (
	"strconv"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestServingContextLength(t *testing.T) {
	const gib = 1 << 30
	for _, tc := range []struct {
		name          string
		trained       int
		bytesPerToken int64
		available     int64
		want          int
	}{
		{"most that fits", 256 << 10, 128 << 10, 9 * gib, 64 << 10},
		{"full context", 128 << 10, 128 << 10, 32 * gib, 128 << 10},
		{"little memory", 256 << 10, 128 << 10, 2 * gib, 16 << 10},
		{"weights don't fit", 256 << 10, 128 << 10, -gib, 16 << 10},
		{"short model", 8 << 10, 128 << 10, 2 * gib, 8 << 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := servingContextLength(tc.trained, tc.bytesPerToken, tc.available); got != tc.want {
				t.Fatalf("got %d tokens, want %d", got, tc.want)
			}
		})
	}
}

func TestAttentionScratch(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if got := (attentionShape{}).scratchPerToken(); got != 0 {
			t.Fatalf("a model without attention needs %d bytes per token, want 0", got)
		}
		before := mlx.ActiveMemory()
		const heads = 8
		// Different key and value widths make Metal materialize the attention scores.
		a := attentionShape{heads: heads, kvHeads: 2, keyDim: 64, valueDim: 32, dtype: mlx.DTypeFloat16}
		got := a.scratchPerToken()
		if mlx.MetalIsAvailable() && got == 0 {
			t.Fatal("didn't measure the attention scores")
		}
		// At most a few copies of a score for each pair of tokens.
		if most := int64(heads * prefillChunkSize() * 4 * 4); got > most {
			t.Fatalf("needs %d bytes per token, want at most %d", got, most)
		}
		if after := mlx.ActiveMemory(); after > before {
			t.Fatalf("kept %d bytes", after-before)
		}
	})
}

func TestConfigureContextMeasuresFullContext(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const length, bytesPerToken = 32 << 10, 1 << 10
		r := Runner{contextLength: length, cacheContextBytes: length * bytesPerToken}
		r.configureContext()
		if least := uint64(servingWorkspace + length*bytesPerToken); r.fullMemory < least {
			t.Fatalf("the full context needs %d bytes, want at least %d", r.fullMemory, least)
		}
	})
}

func TestConfigureContextTinyCacheDoesNotPanic(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := Runner{contextLength: 2 * minServingContext, cacheContextBytes: 1}
		r.configureContext()
		if r.servingContext != r.contextLength {
			t.Fatalf("got %d tokens, want %d", r.servingContext, r.contextLength)
		}
	})
}

func TestConfigureContextLeavesOverhead(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.Itoa(1<<50)) // more than any GPU has
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := Runner{contextLength: 2 * minServingContext, cacheContextBytes: 32 << 20}
		r.configureContext()
		if r.servingContext != minServingContext {
			t.Fatalf("got %d tokens, want %d", r.servingContext, minServingContext)
		}
	})
}

func TestConfigureContextWithoutEstimate(t *testing.T) {
	for _, tc := range []struct {
		name            string
		requested, want int
	}{
		{"decisions and embeddings", 0, 32768},
		{"requested", 4096, 4096},
		{"requested more than the model has", 65536, 32768},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := Runner{contextLength: 32768, requestedContext: tc.requested}
			r.configureContext()
			if r.servingContext != tc.want {
				t.Fatalf("got %d tokens, want %d", r.servingContext, tc.want)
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
	r.configureParallelism()
	if r.parallel != 3 {
		t.Fatal("explicit parallelism changed")
	}
}

func TestModelShapesBudget(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		m := &scoringTestModel{}
		width, cacheBytes, fullBytes, _ := modelShapes(m, nil, 1024)
		// One float32 K/V value per token, two float32 recurrent values,
		// and eight hidden values retained while scoring.
		const target = 2*1024*2*4 + 3*2*4
		const hidden = 2 * 1024 * 8 * 4
		if width != 8 || cacheBytes != target || fullBytes != target+hidden {
			t.Fatalf("width=%d cache=%d full=%d, want 8, %d, and %d", width, cacheBytes, fullBytes, target, target+hidden)
		}
		width, cacheBytes, fullBytes, _ = modelShapes(m, nil, 0)
		if width != 8 || cacheBytes != 0 || fullBytes != 0 {
			t.Fatalf("explicit capacity: width=%d cache=%d full=%d, want 8, 0, and 0", width, cacheBytes, fullBytes)
		}
	})
}
