package qwen4_exp

import (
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

func TestDraftTargetSetAuxHiddenLayersCopies(t *testing.T) {
	m := &Model{}
	ids := []int{5, 15}
	m.SetAuxHiddenLayers(ids)
	ids[0] = 9
	if got := m.auxHiddenLayers; !slices.Equal(got, []int{5, 15}) {
		t.Fatalf("auxHiddenLayers = %v, want [5 15]", got)
	}
}

func TestDraftTargetMeanStreams(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		cfg := &Config{HCCount: 4, HiddenSize: 3}
		values := make([]float32, 2*2*4*3)
		for i := range values {
			values[i] = float32(i%17) - 8
		}
		hidden := mlx.FromValues(values, 2, 2, 12)
		got := meanStreams(hidden, cfg)
		mlx.Eval(got)
		if dims := got.Dims(); !slices.Equal(dims, []int{2, 2, 3}) {
			t.Fatalf("meanStreams dims = %v, want [2 2 3]", dims)
		}
		want := make([]float32, 2*2*3)
		for row := range 4 {
			for i := range 3 {
				for stream := range 4 {
					want[row*3+i] += values[(row*4+stream)*3+i] / 4
				}
			}
		}
		assertClose(t, "stream mean", got.AsType(mlx.DTypeFloat32).Floats(), want)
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
