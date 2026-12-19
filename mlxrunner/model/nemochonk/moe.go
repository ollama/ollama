package nemochonk

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// expertBank is one stacked projection of the routed experts.
type expertBank struct {
	Weight, Scales *mlx.Array
	GroupSize      int
	Bits           int
	Mode           string
}

func (e *expertBank) gather(x, indices *mlx.Array, sorted bool) *mlx.Array {
	if e.Scales == nil {
		return mlx.GatherMM(x, mlx.Transpose(e.Weight, 0, 2, 1), nil, indices, sorted)
	}
	return mlx.GatherQMM(x, e.Weight, e.Scales, nil, nil, indices, true, e.GroupSize, e.Bits, e.Mode, nil, sorted)
}

// shortcutMoE is the latent shortcut MoE. The routed experts read the block
// input (ShortcutRead, ShortcutNorm) in a narrower latent space; the shared
// expert reads the feed-forward input after the mixer has written.
type shortcutMoE struct {
	ShortcutRead *wideRead
	ShortcutNorm *nn.RMSNorm

	Router     *mlx.Array // [E, D] float32
	RouterBias *mlx.Array // [E] float32

	LatentDown nn.LinearLayer
	LatentNorm *nn.RMSNorm
	LatentUp   nn.LinearLayer
	W1, W2     *expertBank

	SharedW1, SharedW2 nn.LinearLayer
}

func (m *shortcutMoE) route(x *mlx.Array, cfg *Config) (indices, weights *mlx.Array) {
	logits := mlx.Matmul(x.AsType(mlx.DTypeFloat32), mlx.Transpose(m.Router, 1, 0))
	scores := mlx.Sigmoid(logits)
	selection := mlx.Add(scores, m.RouterBias)
	if cfg.MoE.RouterBiasSpace == "logit" {
		selection = mlx.Add(logits, m.RouterBias)
	}
	indices = mlx.TopKIndices(selection, int(cfg.MoE.NumExpertsPerTok))
	weights = mlx.TakeAlongAxis(scores, indices, -1)
	weights = mlx.Div(weights, mlx.Sum(weights, -1, true))
	return indices, mlx.MulScalar(weights, cfg.MoE.RoutedScale)
}

// sortedExpertRows is the row count from which the expert gathers sort.
var sortedExpertRows int32 = 64

// sortableBank reports whether MLX's sorted quantized gather is safe for a
// bank. It returns NaN unless both widths are multiples of 64, so other
// banks keep the unsorted path.
func sortableBank(e *expertBank) bool {
	if e.Scales == nil {
		return true
	}
	dims := e.Weight.Dims()
	in := dims[2] * 32 / e.Bits
	return dims[1]%64 == 0 && in%64 == 0
}

func (m *shortcutMoE) Forward(routedIn, sharedIn *mlx.Array, cfg *Config) *mlx.Array {
	dims := routedIn.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	indices, weights := m.route(routedIn, cfg)

	z := m.LatentDown.Forward(routedIn)
	width := int32(z.Dim(2))
	topK := int32(indices.Dim(2))
	n := B * L * topK

	xFlat := mlx.Reshape(z, B*L, 1, 1, width)
	idxFlat := mlx.Reshape(indices, B*L, topK)
	// Sorting the token-expert pairs by expert lets the gathers read each
	// expert once, which pays off for prefill.
	sorted := B*L >= sortedExpertRows && sortableBank(m.W1) && sortableBank(m.W2)
	var invOrder *mlx.Array
	if sorted {
		all := mlx.Flatten(idxFlat)
		order := mlx.Argsort(all, 0)
		invOrder = mlx.Argsort(order, 0)
		xFlat = mlx.ExpandDims(mlx.Take(mlx.Squeeze(xFlat, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
		idxFlat = mlx.Reshape(mlx.Take(all, order, 0), n, 1)
	}
	hidden := clampedReLU2(m.W1.gather(xFlat, idxFlat, sorted), cfg.ClampScale)
	down := m.W2.gather(hidden, idxFlat, sorted)

	// The expert outputs are weighted and summed in FP32.
	routed := mlx.GatherWeightedSum(mlx.Reshape(down, n, width), mlx.Reshape(weights, B*L, topK), invOrder)
	routed = mlx.Reshape(routed, B, L, width)
	routed = m.LatentUp.Forward(m.LatentNorm.Forward(routed, cfg.NormEps))

	shared := m.SharedW2.Forward(clampedReLU2(m.SharedW1.Forward(sharedIn), cfg.ClampScale))
	return mlx.Add(routed, shared)
}
