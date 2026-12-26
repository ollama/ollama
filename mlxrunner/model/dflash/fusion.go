package dflash

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Draft-forward fusions. normRope fuses the per-head RMSNorm and RoPE
// of q and k (and the context keys) into one launch each;
// dflashConvAddNorm fuses the dynamic convolution's finish half, the residual
// add and the next sublayer's RMSNorm into one launch. Both fall back to the
// stock path whenever the fused kernel cannot take the shapes, and both are
// bit-exact against it.

// normRope returns the fused norm+transpose+RoPE of a [B, T, H, D]
// projection, or nil when this attention's pattern cannot take the kernel.
func (a *Attention) normRope(x *mlx.Array, norm *nn.RMSNorm, positions *mlx.Array, heads int, cfg *Config) *mlx.Array {
	if a.NoRoPE || cfg.RopeInterleaved || positions == nil {
		return nil
	}
	return normRope(x, norm.Weight, positions, heads, x.Dim(1), int(cfg.HeadDim), cfg.RopeTheta, cfg.RopeInterleaved, cfg.RMSNormEps)
}

// dflashConvAddNorm returns the residual sum of x plus the convolution's
// finish half of h, with the normalization of that sum, as one fused launch
// when the kernel takes the shapes, else the stock finish, add and norm.
func dflashConvAddNorm(x, h, taps *mlx.Array, conv *convolution, norm *nn.RMSNorm, eps float32) (sum, normed *mlx.Array) {
	if norm != nil && conv != nil {
		if s, n := convAddNorm(x, h, taps, conv, norm, eps); s != nil {
			return s, n
		}
	}
	return dflashAddNorm(x, conv.finish(h, taps), norm, eps)
}

// dflashAddNorm returns the residual sum x + conv and its normalization.
func dflashAddNorm(x, conv *mlx.Array, norm *nn.RMSNorm, eps float32) (sum, normed *mlx.Array) {
	sum = x.Add(conv)
	if norm != nil {
		normed = norm.Forward(sum, eps)
	}
	return sum, normed
}
