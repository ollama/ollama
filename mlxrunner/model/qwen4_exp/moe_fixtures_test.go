package qwen4_exp

import (
	"math/rand/v2"

	"github.com/ollama/ollama/mlx"
)

// MoE test shapes: the model's routing width and projections.
const (
	testTopK   = 8
	testHidden = 2048
	testWidth  = 512

	// testKernelExperts sizes the kernel tests' banks: the kernels index any
	// expert id, so the count only sets how much fixture data to build.
	testKernelExperts = 16
)

// randomExpertBank returns an NVFP4 expert bank of random weights: packed
// [experts, outputs, width/8] words, E4M3 block scales in a safe exponent
// range and a per-expert global scale.
func randomExpertBank(random *rand.Rand, experts, outputs, width int) *expertProjection {
	words := make([]uint32, experts*outputs*width/8)
	for i := range words {
		words[i] = random.Uint32()
	}
	blocks := make([]uint8, experts*outputs*width/16)
	for i := range blocks {
		blocks[i] = uint8(56 + random.IntN(16))
	}
	globals := make([]float32, experts)
	// Global scales that make the expert outputs O(1) for unit-variance rows.
	for i := range globals {
		globals[i] = float32(8 + 8*random.Float64())
	}
	return &expertProjection{
		Weight:      mlx.FromValues(words, experts, outputs, width/8),
		Scales:      mlx.FromValues(blocks, experts, outputs, width/16),
		GlobalScale: mlx.FromValues(globals, experts),
		GroupSize:   16,
		Bits:        4,
		Mode:        "nvfp4",
	}
}

// expertInputs returns one verify batch of rows rows: activations
// [rows, 1, 1, hidden] in BF16, testTopK distinct experts per row
// [rows, topK] and routing weights [rows, topK].
func expertInputs(random *rand.Rand, rows, experts int) (x, indices, scores *mlx.Array) {
	values := make([]float32, rows*testHidden)
	for i := range values {
		values[i] = float32(random.NormFloat64())
	}
	x = mlx.FromValues(values, rows, testHidden).AsType(mlx.DTypeBFloat16).Reshape(rows, 1, 1, testHidden)
	weights := make([]float32, rows*testTopK)
	for i := range weights {
		weights[i] = random.Float32()
	}
	order := random.Perm(experts)
	ids := make([]uint32, 0, rows*testTopK)
	for r := range rows {
		for j := range testTopK {
			ids = append(ids, uint32(order[(r*testTopK+j)%experts]))
		}
	}
	return x, mlx.FromValues(ids, rows, testTopK), mlx.FromValues(weights, rows, testTopK).AsType(mlx.DTypeBFloat16)
}
