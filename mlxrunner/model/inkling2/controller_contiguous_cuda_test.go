package inkling2

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDAControllerContiguousExpansion(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() {
			t.Skip("requires the CUDA controller projection")
		}
		mlx.Scoped(func() {
			const width, rank = 2304, 64
			const columns = 2 * width
			rng := rand.New(rand.NewPCG(61, 67))
			var stock, candidate *loopControllers
			var stockGates, candidateGates [4]messageGate
			mlx.ScopedEval(func() []*mlx.Array {
				down := draftTestValues(rng, 0.02, 4, rank, columns)
				gates := make([]*mlx.Array, 4)
				for i := range gates {
					start := float64(i * width * rank)
					values := mlx.Arange(start, start+width*rank, 1, mlx.DTypeFloat32).Reshape(width, rank)
					gain := mlx.MulScalar(mlx.Sin(mlx.MulScalar(values, 0.013)), 0.05)
					forget := mlx.MulScalar(mlx.Sin(mlx.MulScalar(values, 0.037)), 0.08)
					gates[i] = mlx.Concatenate([]*mlx.Array{gain, forget}, 0)
				}
				stock = stackLoopControllers(down, gates, false)
				candidate = stackLoopControllers(down, gates, true)
				for i := range stockGates {
					stockGates[i] = stock.gate(i)
					candidateGates[i] = candidate.gate(i)
				}
				return mlx.Collect(&struct {
					Banks []*loopControllers
					Gates [][]messageGate
				}{[]*loopControllers{stock, candidate}, [][]messageGate{stockGates[:], candidateGates[:]}})
			})
			requireIdentical(t, "controller bank", candidate.Gates, stock.Gates)
			requireIdentical(t, "attention controller bank", candidate.AttentionGates, stock.AttentionGates)
			for i, gate := range candidateGates {
				weight := gate.Gates.Squeeze(0).Transpose(1, 0)
				probe, ok := controllerBackingProbe.ApplyCUDA(mlx.KernelLaunch{
					Inputs: []*mlx.Array{candidate.Gates, candidate.AttentionGates, weight},
					Ints: []mlx.KernelIntArg{
						{Name: "Rank", Value: rank}, {Name: "Columns", Value: columns}, {Name: "Slot", Value: i},
					},
					Outputs:     []mlx.KernelOutput{{Name: "valid", Shape: []int32{1}, DType: mlx.DTypeInt32}},
					Grid:        [3]int{1, 1, 1},
					ThreadGroup: [3]int{1, 1, 1},
				})
				if !ok || probe[0].Int() != 1 {
					t.Fatalf("controller %d does not alias the expected contiguous span of the bank", i)
				}
			}
			for _, shape := range [][2]int{{8, 1}, {1, 1}, {8, 2}, {2, 9}} {
				mlx.Scoped(func() {
					b, q := shape[0], shape[1]
					compressed := draftTestValues(rng, 0.2, b, q, rank).AsType(mlx.DTypeFloat32)
					input := draftTestValues(rng, 0.15, b, q, width).AsType(mlx.DTypeFloat32)
					for i, gate := range candidateGates {
						message := draftTestValues(rng, 0.12, b, q, width).AsType(mlx.DTypeFloat32)
						name := fmt.Sprintf("B%d Q%d slot %d", b, q, i)
						requireIdentical(t, name+" expansion", gate.projectExpansion(compressed), stockGates[i].projectExpansion(compressed))
						requireIdentical(t, name+" output", gate.applyGraph(input, message), stockGates[i].applyGraph(input, message))
					}
				})
			}
			t.Log("controller_contiguous identical weights, shared backing, and exact B8 Q1 / B1 Q1 / B8 Q2 / B2 Q9 outputs")
		})
	})
}

var controllerBackingProbe = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_controller_backing_probe",
	Inputs:  []string{"bank", "attention", "weight"},
	Outputs: []string{"valid"},
	Strided: true,
	CUDA: mlx.KernelSource{Source: `
const unsigned long long base = reinterpret_cast<unsigned long long>(bank);
valid[0] = reinterpret_cast<unsigned long long>(attention) == base &&
           reinterpret_cast<unsigned long long>(weight) == base + Slot * Rank * Columns * sizeof(float) &&
           bank_strides[0] == Rank * Columns && bank_strides[1] == 1 && bank_strides[2] == Rank &&
           attention_strides[0] == Rank * Columns && attention_strides[1] == 1 && attention_strides[2] == Rank &&
           weight_strides[0] == Rank && weight_strides[1] == 1;
`},
})
