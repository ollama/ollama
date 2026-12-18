package qwen4_exp

import (
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The draftTarget contract is asserted against the real interface where it is
// declared: mlxrunner/model/dflash/qwen4_target_test.go.

func TestDraftTargetNumLayers(t *testing.T) {
	m := &Model{Layers: make([]*Layer, 3)}
	if got := m.NumLayers(); got != 3 {
		t.Fatalf("NumLayers() = %d, want 3", got)
	}
}

// A block draft keeps its fixed depth with the confidence cut on this MoE
// target rather than an adaptive prefix.
func TestDraftTargetKeepsConfidenceCut(t *testing.T) {
	if (&Model{}).AdaptiveDraftDepth() {
		t.Fatal("AdaptiveDraftDepth() = true, want the fixed depth with its confidence cut")
	}
}

func TestDraftTargetSetAuxHiddenLayersCopies(t *testing.T) {
	m := &Model{}
	ids := []int{5, 15}
	m.SetAuxHiddenLayers(ids)
	ids[0] = 9
	if got := m.auxHiddenLayers; !slices.Equal(got, []int{5, 15}) {
		t.Fatalf("auxHiddenLayers = %v, want [5 15]", got)
	}
}

// Layer-output taps read the mean of a tapped layer's streams; layer-input
// taps read the stream the next layer's attention connection mixed, or the
// final mixer's output after the last layer, in tap order.
func TestDraftTargetTaps(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := &Config{HCCount: 2, HiddenSize: 2}
		values := func(v ...float32) *mlx.Array { return mlx.FromValues(v, 1, 1, len(v)) }
		outputs := []*mlx.Array{values(1, 2, 3, 4), values(5, 6, 7, 8), values(-1, 0, 3, 2)}
		inputs := []*mlx.Array{values(10, 11), values(20, 21), values(30, 31)}
		mixed := values(40, 41)
		collect := func(layerInputs bool) [][]float32 {
			m := &Model{Config: cfg}
			m.SetAuxHiddenLayers([]int{0, 2})
			m.TapLayerInputs(layerInputs)
			taps := m.newTaps()
			for i := range outputs {
				taps.layer(i, inputs[i], outputs[i])
			}
			features := taps.finish(mixed)
			mlx.Eval(features...)
			out := make([][]float32, len(features))
			for i, f := range features {
				out[i] = f.AsType(mlx.DTypeFloat32).Floats()
			}
			return out
		}

		if got, want := collect(false), [][]float32{{2, 3}, {1, 1}}; !slices.EqualFunc(got, want, slices.Equal) {
			t.Fatalf("layer-output taps = %v, want %v", got, want)
		}
		if got, want := collect(true), [][]float32{{20, 21}, {40, 41}}; !slices.EqualFunc(got, want, slices.Equal) {
			t.Fatalf("layer-input taps = %v, want %v", got, want)
		}
	})
}

func TestDraftTargetBorrowedTableAndHead(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		table := []float32{0, 1, 2, 3, 4, 5}
		head := []float32{1, 0, 0, 1}
		m := &Model{
			EmbedTokens: nn.NewEmbedding(mlx.FromValues(table, 3, 2)),
			LMHead:      nn.NewLinear(mlx.FromValues(head, 2, 2), nil),
		}
		emb := m.TokenEmbeddings(mlx.FromValues([]int32{2, 0}, 1, 2))
		logits := m.RawLogits(emb)
		mlx.Eval(logits)
		assertClose(t, "raw logits", logits.AsType(mlx.DTypeFloat32).Floats(), []float32{4, 5, 0, 1})
	})
}

// An 8-bit head drafts through a 4-bit affine copy close to it; any other head
// stays the target's, read through RawLogits.
func TestDraftHead(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const vocab, hidden = 64, 128
		values := make([]float32, vocab*hidden)
		for i := range values {
			values[i] = float32((i*37)%101-50) * 0.01
		}
		w := mlx.FromValues(values, vocab, hidden).AsType(mlx.DTypeBFloat16)
		for _, head := range []nn.LinearLayer{nn.NewLinear(w, nil), nn.NewQuantizedLinear(w, nil, 64, 4, "affine")} {
			if got := (&Model{LMHead: head}).DraftHead(); got != nil {
				t.Fatalf("DraftHead of a %T head = %T, want nil", head, got)
			}
		}

		head := nn.NewQuantizedLinear(w, nil, 64, 8, "affine")
		draft, ok := (&Model{LMHead: head}).DraftHead().(*nn.QuantizedLinear)
		if !ok || draft.Bits != 4 || draft.Mode != "affine" {
			t.Fatalf("DraftHead of an 8-bit head = %+v, want a 4-bit affine copy", draft)
		}
		x := mlx.FromValues(values[:2*hidden], 1, 2, hidden).AsType(mlx.DTypeBFloat16)
		got, want := draft.Forward(x).AsType(mlx.DTypeFloat32), head.Forward(x).AsType(mlx.DTypeFloat32)
		mlx.Eval(got, want)
		var peak, worst float64
		for i, v := range want.Floats() {
			peak = math.Max(peak, math.Abs(float64(v)))
			worst = math.Max(worst, math.Abs(float64(got.Floats()[i]-v)))
		}
		if !(worst <= 0.1*peak) {
			t.Fatalf("4-bit draft head max error %g against 8-bit peak %g", worst, peak)
		}
	})
}
