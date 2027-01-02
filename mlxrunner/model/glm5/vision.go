package glm5

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type visionConfig struct {
	Layers   int     `json:"depth"`
	Hidden   int     `json:"hidden_size"`
	Output   int     `json:"out_hidden_size"`
	Heads    int     `json:"num_heads"`
	Channels int     `json:"in_channels"`
	Patch    int     `json:"patch_size"`
	Frames   int     `json:"temporal_patch_size"`
	Merge    int     `json:"spatial_merge_size"`
	Eps      float32 `json:"rms_norm_eps"`
	Limit    float32 `json:"swiglu_limit"`
	Rope     struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

func (v visionConfig) validate(hidden int, imageToken int32, vocab int) error {
	if v.Layers <= 0 || v.Heads <= 0 || v.Hidden <= 0 || v.Hidden%v.Heads != 0 || (v.Hidden/v.Heads)%4 != 0 || v.Output != hidden || v.Channels != 3 ||
		v.Patch <= 0 || v.Frames <= 0 || v.Merge <= 0 || v.Eps <= 0 || v.Limit <= 0 || imageToken <= 0 || int(imageToken) >= vocab {
		return fmt.Errorf("invalid GLM Flash vision configuration")
	}
	return nil
}

type visionBlock struct {
	AttentionNorm, MLPNorm, QueryNorm, KeyNorm *nn.RMSNorm
	QKV, Out                                   nn.LinearLayer
	FFN                                        *mlp
}

type visionTower struct {
	Patch, Merge, Projection *nn.Linear
	PostNorm                 *nn.RMSNorm
	ProjectionNorm           *nn.LayerNorm
	Blocks                   []visionBlock
	FFN                      *mlp
	config                   visionConfig
}

func loadVision(w *weights, cfg *visionConfig) *visionTower {
	const path = "model.visual"
	v := &visionTower{config: *cfg, Blocks: make([]visionBlock, cfg.Layers)}
	patch := w.tensor(path + ".patch_embed.proj.weight")
	downsample := w.tensor(path + ".downsample.weight")
	if w.err != nil {
		return v
	}
	if patch.NumDims() != 5 || patch.Dim(0) != cfg.Hidden || patch.Dim(1) != cfg.Channels || patch.Dim(2) != cfg.Frames || patch.Dim(3) != cfg.Patch || patch.Dim(4) != cfg.Patch ||
		downsample.NumDims() != 4 || downsample.Dim(0) != cfg.Output || downsample.Dim(1) != cfg.Hidden || downsample.Dim(2) != cfg.Merge || downsample.Dim(3) != cfg.Merge {
		w.err = fmt.Errorf("invalid GLM Flash vision convolution weights")
		return v
	}
	v.Patch = nn.NewLinear(patch.Reshape(cfg.Hidden, -1), w.tensor(path+".patch_embed.proj.bias"))
	v.Merge = nn.NewLinear(downsample.Reshape(cfg.Output, -1), w.tensor(path+".downsample.bias"))
	v.PostNorm = w.norm(path+".post_layernorm", cfg.Eps)
	merger := path + ".merger"
	projection := w.tensor(merger + ".proj.weight")
	if w.err != nil {
		return v
	}
	v.Projection = nn.NewLinear(projection, nil)
	v.ProjectionNorm = &nn.LayerNorm{Weight: w.tensor(merger + ".post_projection_norm.weight"), Bias: w.tensor(merger + ".post_projection_norm.bias")}
	v.FFN = loadMLP(w, merger, cfg.Limit)
	for i := range v.Blocks {
		block := fmt.Sprintf("%s.blocks.%d", path, i)
		v.Blocks[i] = visionBlock{
			AttentionNorm: w.norm(block+".norm1", cfg.Eps), MLPNorm: w.norm(block+".norm2", cfg.Eps),
			QueryNorm: w.norm(block+".attn.q_norm", cfg.Eps), KeyNorm: w.norm(block+".attn.k_norm", cfg.Eps),
			QKV: w.linear(block + ".attn.qkv"), Out: w.linear(block + ".attn.proj"), FFN: loadMLP(w, block+".mlp", cfg.Limit),
		}
	}
	return v
}

type imageGrid struct{ rows, cols int }

func (v *visionTower) forward(pixels *mlx.Array, grid imageGrid) *mlx.Array {
	cfg := v.config
	width := cfg.Hidden / cfg.Heads
	x := v.Patch.Forward(pixels.AsType(v.Patch.Weight.DType()))
	cos, sin := visionRotary(grid, cfg.Merge, width, cfg.Rope.Theta)
	for i := range v.Blocks {
		x = v.Blocks[i].forward(x, cos, sin, cfg.Heads)
	}
	x = visionRMSNorm(x, v.PostNorm).Reshape(-1, cfg.Merge, cfg.Merge, cfg.Hidden).Transpose(0, 3, 1, 2).Reshape(-1, cfg.Hidden*cfg.Merge*cfg.Merge)
	x = v.ProjectionNorm.Forward(v.Projection.Forward(v.Merge.Forward(x)))
	return v.FFN.forward(mlx.GELU(x.AsType(mlx.DTypeFloat32)).AsType(x.DType()))
}

func (b *visionBlock) forward(x, cos, sin *mlx.Array, heads int) *mlx.Array {
	tokens, hidden := x.Dim(0), x.Dim(1)
	width := hidden / heads
	all := b.QKV.Forward(visionRMSNorm(x, b.AttentionNorm)).Reshape(tokens, 3, heads, width)
	q := visionRMSNorm(all.Slice(mlx.Slice(), mlx.Slice(0, 1), mlx.Slice(), mlx.Slice()).Reshape(tokens, heads, width), b.QueryNorm)
	k := visionRMSNorm(all.Slice(mlx.Slice(), mlx.Slice(1, 2), mlx.Slice(), mlx.Slice()).Reshape(tokens, heads, width), b.KeyNorm)
	q = mlx.ExpandDims(rotateVision(q, cos, sin).Transpose(1, 0, 2), 0)
	k = mlx.ExpandDims(rotateVision(k, cos, sin).Transpose(1, 0, 2), 0)
	value := all.Slice(mlx.Slice(), mlx.Slice(2, 3), mlx.Slice(), mlx.Slice()).Transpose(1, 2, 0, 3)
	out := visionAttention(q, k, value, attentionScale(width))
	x = x.Add(b.Out.Forward(out.Transpose(0, 2, 1, 3).Reshape(tokens, hidden)))
	return x.Add(b.FFN.forward(visionRMSNorm(x, b.MLPNorm)))
}

// The vision checkpoint rounds normalized activations before multiplying
// by the learned weights. The difference accumulates through the tower.
func visionRMSNorm(x *mlx.Array, norm *nn.RMSNorm) *mlx.Array {
	xnorm := mlx.RMSNormFn(x.AsType(mlx.DTypeFloat32), nil, norm.Eps).AsType(x.DType())
	return mlx.Mul(xnorm, norm.Weight)
}

// Keep the checkpoint's BF16 rounding between the score matrix, the
// softmax, and the value product. Tile queries to bound each score tensor.
func visionAttention(q, k, v *mlx.Array, scale float32) *mlx.Array {
	const scoreBytes = 64 << 20
	length := q.Dim(2)
	rows := max(1, scoreBytes/(4*q.Dim(1)*k.Dim(2)))
	key := k.Transpose(0, 1, 3, 2)
	var parts []*mlx.Array
	for start := 0; start < length; start += rows {
		query := q.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(start, min(start+rows, length)), mlx.Slice())
		logits := query.Matmul(key).AsType(mlx.DTypeFloat32)
		logits = mlx.MulScalar(logits, scale).AsType(q.DType()).AsType(mlx.DTypeFloat32)
		probabilities := mlx.SoftmaxAxis(logits, -1, true).AsType(q.DType())
		parts = append(parts, probabilities.Matmul(v))
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return mlx.Concatenate(parts, 2)
}

func visionRotary(grid imageGrid, merge, width int, base float64) (*mlx.Array, *mlx.Array) {
	if base == 0 {
		base = 10000
	}
	quarter := width / 4
	angles := make([]float32, 0, grid.rows*grid.cols*(width/2))
	for blockY := 0; blockY < grid.rows; blockY += merge {
		for blockX := 0; blockX < grid.cols; blockX += merge {
			for y := range merge {
				for x := range merge {
					for _, position := range []int{blockY + y, blockX + x} {
						for i := range quarter {
							angles = append(angles, float32(float64(position)*math.Pow(base, -float64(i)/float64(quarter))))
						}
					}
				}
			}
		}
	}
	freq := mlx.FromValues(angles, grid.rows*grid.cols, 1, width/2)
	freq = mlx.Concatenate([]*mlx.Array{freq, freq}, -1)
	return mlx.Cos(freq), mlx.Sin(freq)
}

func rotateVision(x, cos, sin *mlx.Array) *mlx.Array {
	fp32 := x.AsType(mlx.DTypeFloat32)
	half := x.Dim(2) / 2
	first := fp32.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, half))
	second := fp32.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(half, 2*half))
	rotated := mlx.Concatenate([]*mlx.Array{mlx.Neg(second), first}, -1)
	return mlx.Mul(fp32, cos).Add(mlx.Mul(rotated, sin)).AsType(x.DType())
}
