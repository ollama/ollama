package qwen4_exp

import (
	"math/rand/v2"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type mxfp8Weight struct{ w, scales *mlx.Array }

func randomMXFP8(random *rand.Rand, outputs, ins int) mxfp8Weight {
	w, sc, _ := mlx.Quantize(randomBF16(random, -6, outputs, ins), 32, 8, "mxfp8")
	mlx.Eval(w, sc)
	return mxfp8Weight{w, sc}
}

func (w mxfp8Weight) linear() *nn.QuantizedLinear {
	return &nn.QuantizedLinear{Weight: w.w, Scales: w.scales, GroupSize: 32, Bits: 8, Mode: "mxfp8"}
}

func stockMXFP8(x *mlx.Array, w mxfp8Weight) *mlx.Array {
	return w.linear().Forward(x)
}

func mmaMXFP8(x *mlx.Array, w mxfp8Weight) *mlx.Array {
	return mxfp8Project(w.linear(), x)
}
