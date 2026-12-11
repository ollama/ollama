package molmo3

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Vision contains the image encoder and its text-space connector.
type Vision struct {
	Config  *VisionConfig
	Adapter *AdapterConfig

	PatchEmbedding                       *nn.Linear
	PositionalEmbedding                  *mlx.Array
	Layers                               []*VisionLayer
	PositionProjection                   *nn.Linear
	PoolingQuery                         *nn.Linear
	PoolingKey                           *nn.Linear
	PoolingValue                         *nn.Linear
	PoolingPositionBias                  *mlx.Array
	ProjectorGate                        *nn.Linear
	ProjectorOutput                      *nn.Linear
	ProjectorUp                          *nn.Linear
	SubpatchProjection                   *nn.Linear
	SubpatchConvWeight, SubpatchConvBias *mlx.Array
	MaskAffinityWeight, MaskAffinityBias *mlx.Array
}

type VisionLayer struct {
	Attention       *VisionAttention
	FeedForward     *VisionFeedForward
	AttentionNorm   *nn.LayerNorm
	FeedForwardNorm *nn.LayerNorm
}

type VisionAttention struct {
	Query  *nn.Linear
	Key    *nn.Linear
	Value  *nn.Linear
	Output *nn.Linear
}

type VisionFeedForward struct {
	Input  *nn.Linear
	Output *nn.Linear
}

func (v *Vision) LoadWeights(tensors map[string]*mlx.Array) error {
	var err error
	if v.PatchEmbedding, err = visionLinear(tensors, "model.vit.patch_embedding", true); err != nil {
		return err
	}
	if v.PositionalEmbedding, err = requireTensor(tensors, "model.vit.positional_embedding"); err != nil {
		return err
	}
	v.Layers = make([]*VisionLayer, v.Config.NumHiddenLayers)
	for i := range v.Layers {
		prefix := fmt.Sprintf("model.vit.transformer.resblocks.%d", i)
		layer := &VisionLayer{}
		if layer.AttentionNorm, err = visionLayerNorm(tensors, prefix+".attention_norm", v.Config.LayerNormEps); err != nil {
			return err
		}
		if layer.FeedForwardNorm, err = visionLayerNorm(tensors, prefix+".ffn_norm", v.Config.LayerNormEps); err != nil {
			return err
		}
		attention := &VisionAttention{}
		if attention.Query, err = visionLinear(tensors, prefix+".attention.wq", true); err != nil {
			return err
		}
		if attention.Key, err = visionLinear(tensors, prefix+".attention.wk", true); err != nil {
			return err
		}
		if attention.Value, err = visionLinear(tensors, prefix+".attention.wv", true); err != nil {
			return err
		}
		if attention.Output, err = visionLinear(tensors, prefix+".attention.wo", true); err != nil {
			return err
		}
		feedForward := &VisionFeedForward{}
		if feedForward.Input, err = visionLinear(tensors, prefix+".feed_forward.w1", true); err != nil {
			return err
		}
		if feedForward.Output, err = visionLinear(tensors, prefix+".feed_forward.w2", true); err != nil {
			return err
		}
		layer.Attention, layer.FeedForward = attention, feedForward
		v.Layers[i] = layer
	}
	if v.PositionProjection, err = visionLinear(tensors, "model.subpatch_pos_embed.proj", true); err != nil {
		return err
	}
	if v.PoolingQuery, err = visionLinear(tensors, "model.connector.image_pooling_2d.wq", true); err != nil {
		return err
	}
	if v.PoolingKey, err = visionLinear(tensors, "model.connector.image_pooling_2d.wk", true); err != nil {
		return err
	}
	if v.PoolingValue, err = visionLinear(tensors, "model.connector.image_pooling_2d.wv", true); err != nil {
		return err
	}
	if v.PoolingPositionBias, err = requireTensor(tensors, "model.connector.positional_embeddings.bias"); err != nil {
		return err
	}
	if v.ProjectorGate, err = visionLinear(tensors, "model.connector.image_projector.w1", false); err != nil {
		return err
	}
	if v.ProjectorOutput, err = visionLinear(tensors, "model.connector.image_projector.w2", false); err != nil {
		return err
	}
	if v.ProjectorUp, err = visionLinear(tensors, "model.connector.image_projector.w3", false); err != nil {
		return err
	}
	return nil
}

func requireTensor(tensors map[string]*mlx.Array, name string) (*mlx.Array, error) {
	tensor := tensors[name]
	if tensor == nil {
		return nil, fmt.Errorf("missing weight: %s", name)
	}
	return tensor, nil
}

func visionLinear(tensors map[string]*mlx.Array, name string, bias bool) (*nn.Linear, error) {
	weight, err := requireTensor(tensors, name+".weight")
	if err != nil {
		return nil, err
	}
	var biasArray *mlx.Array
	if bias {
		if biasArray, err = requireTensor(tensors, name+".bias"); err != nil {
			return nil, err
		}
	}
	return nn.NewLinear(weight, biasArray), nil
}

func visionLayerNorm(tensors map[string]*mlx.Array, name string, eps float32) (*nn.LayerNorm, error) {
	weight, err := requireTensor(tensors, name+".weight")
	if err != nil {
		return nil, err
	}
	bias, err := requireTensor(tensors, name+".bias")
	if err != nil {
		return nil, err
	}
	return &nn.LayerNorm{Weight: weight, Bias: bias, Eps: eps}, nil
}

func (v *Vision) Encode(pixels, pooling, positions *mlx.Array) *mlx.Array {
	features, _, _, _ := v.encode(pixels, pooling, positions, false)
	return features
}

func (v *Vision) encodeGrounding(pixels, pooling, positions *mlx.Array) (*mlx.Array, *mlx.Array, *mlx.Array, *mlx.Array) {
	return v.encode(pixels, pooling, positions, true)
}

func (v *Vision) encode(pixels, pooling, positions *mlx.Array, grounding bool) (*mlx.Array, *mlx.Array, *mlx.Array, *mlx.Array) {
	B, T, N := int32(pixels.Dim(0)), int32(pixels.Dim(1)), int32(pixels.Dim(2))
	x := pixels.AsType(mlx.DTypeFloat32)
	x = x.Divide(mlx.FromValue(float32(255))).Multiply(mlx.FromValue(float32(2))).Subtract(mlx.FromValue(float32(1)))
	x = x.Reshape(int(B*T), int(N), int(v.Config.PatchSize*v.Config.PatchSize*3)).AsType(v.PatchEmbedding.Weight.DType())
	x = v.PatchEmbedding.Forward(x)
	x = x.Add(v.PositionalEmbedding)

	hidden := make([]*mlx.Array, 0, len(v.Layers))
	for _, layer := range v.Layers {
		x = layer.Forward(x, v.Config)
		hidden = append(hidden, x)
	}
	taps := make([]*mlx.Array, len(v.Adapter.VisionFeatureLayer))
	for i, index := range v.Adapter.VisionFeatureLayer {
		taps[i] = hidden[index]
	}
	features := mlx.Concatenate(taps, -1).Reshape(int(B), int(T*N), -1)
	features = features.Add(v.positionFeatures(positions, B, T*N).AsType(features.DType()))

	P, S, D := int32(pooling.Dim(1)), int32(pooling.Dim(2)), int32(features.Dim(2))
	zero := mlx.FromValue(0).AsType(pooling.DType())
	valid := pooling.Greater(mlx.FromValue(-1).AsType(pooling.DType()))
	indices := mlx.BroadcastTo(mlx.Maximum(pooling, zero).ExpandDims(-1), B, P, S, D)
	gatherInput := mlx.BroadcastTo(features.ExpandDims(2), B, T*N, S, D)
	gathered := gatherInput.TakeAlongAxis(indices, 1)
	validFeatures := valid.ExpandDims(-1).AsType(gathered.DType())
	gathered = gathered.Multiply(validFeatures)
	image := v.connect(gathered.Reshape(int(B*P), int(S), int(D)), valid.Reshape(int(B*P), int(S)))
	if !grounding {
		return image, nil, nil, nil
	}
	conv := v.subpatchConvolution(features)
	convIndices := mlx.BroadcastTo(mlx.Maximum(pooling, zero).ExpandDims(-1), B, P, S, int32(conv.Dim(-1)))
	conv = mlx.BroadcastTo(conv.ExpandDims(2), B, T*N, S, int32(conv.Dim(-1))).TakeAlongAxis(convIndices, 1)
	conv = conv.Multiply(valid.ExpandDims(-1).AsType(conv.DType()))
	return image, gathered, conv, v.maskDiffusionWeights(features)
}

func (v *Vision) loadGrounding(tensors map[string]*mlx.Array) error {
	var err error
	if v.SubpatchProjection, err = visionLinear(tensors, "model.subpatch_conv.proj", true); err != nil {
		return err
	}
	w := v.SubpatchProjection.Weight
	if w.NumDims() != 4 || w.Dim(2) != 1 || w.Dim(3) != 1 {
		return fmt.Errorf("molmo3: invalid subpatch projection shape %v", w.Dims())
	}
	v.SubpatchProjection.Weight = w.Reshape(w.Dim(0), w.Dim(1))
	if v.SubpatchConvWeight, err = requireTensor(tensors, "model.subpatch_conv.conv.weight"); err != nil {
		return err
	}
	if v.SubpatchConvBias, err = requireTensor(tensors, "model.subpatch_conv.conv.bias"); err != nil {
		return err
	}
	if v.MaskAffinityWeight, err = requireTensor(tensors, "model.mask_affinity.conv.weight"); err != nil {
		return err
	}
	if v.MaskAffinityBias, err = requireTensor(tensors, "model.mask_affinity.conv.bias"); err != nil {
		return err
	}
	return nil
}

func groundingConv(x, weight, bias *mlx.Array) *mlx.Array {
	w := mlx.Contiguous(weight.Transpose(0, 2, 3, 1), false)
	pad := int32((weight.Dim(2) - 1) / 2)
	return mlx.Conv2d(x, w, 1, 1, pad, pad, 1, 1, 1).Add(bias)
}

func (v *Vision) subpatchConvolution(features *mlx.Array) *mlx.Array {
	b, n, d := features.Dim(0), features.Dim(1), features.Dim(2)
	grid := int(v.Config.ImageSize[0] / v.Config.PatchSize)
	x := mlx.GELU(v.SubpatchProjection.Forward(features.Reshape(b*n, d)))
	width := x.Dim(-1)
	x = groundingConv(x.Reshape(b*n/(grid*grid), grid, grid, width), v.SubpatchConvWeight, v.SubpatchConvBias)
	return x.Reshape(b, n, width).AsType(features.DType())
}

func (v *Vision) maskDiffusionWeights(features *mlx.Array) *mlx.Array {
	b, n, d := features.Dim(0), features.Dim(1), features.Dim(2)
	grid := int(v.Config.ImageSize[0] / v.Config.PatchSize)
	crops := b * n / (grid * grid)
	x := groundingConv(features.Reshape(crops, grid, grid, d), v.MaskAffinityWeight, v.MaskAffinityBias)
	// The checkpoint packs channel, subpixel-y, subpixel-x, as pixel_shuffle.
	r := int(math.Sqrt(float64(x.Dim(3) / 8)))
	x = x.Reshape(crops, grid, grid, 8, r, r).Transpose(0, 1, 4, 2, 5, 3)
	x = mlx.Contiguous(x, false).Reshape(crops, grid*r, grid*r, 8)
	return x.Transpose(0, 3, 1, 2).AsType(features.DType())
}

func (v *Vision) positionFeatures(positions *mlx.Array, B, rows int32) *mlx.Array {
	half := mlx.Arange(0, 512, 2, mlx.DTypeFloat32)
	div := mlx.Exp(half.Multiply(mlx.FromValue(float32(-math.Log(10000) / 512))))
	angles := positions.AsType(mlx.DTypeFloat32).Reshape(int(B), int(rows), 3, 1).Multiply(div)
	embedded := mlx.Stack([]*mlx.Array{mlx.Sin(angles), mlx.Cos(angles)}, -1)
	embedded = embedded.Reshape(int(B), int(rows), 1536).AsType(v.PositionProjection.Weight.DType())
	return v.PositionProjection.Forward(embedded)
}

func (v *Vision) connect(toPool, mask *mlx.Array) *mlx.Array {
	S := int32(toPool.Dim(1))
	bias := v.PoolingPositionBias.Slice(mlx.Slice(0, int(S)), mlx.Slice())
	toPool = toPool.Add(bias)
	denom := mlx.Maximum(mask.AsType(mlx.DTypeFloat32).SumAxis(-1, false), mlx.FromValue(float32(1)))
	query := toPool.SumAxis(1, true).Divide(denom.Reshape(denom.Dim(0), 1, 1).AsType(toPool.DType()))
	pooled := v.poolingAttention(query, toPool, mask)
	return v.ProjectorOutput.Forward(mlx.SwiGLU(v.ProjectorGate.Forward(pooled), v.ProjectorUp.Forward(pooled))).Reshape(pooled.Dim(0), -1)
}

func (v *Vision) poolingAttention(query, toPool, mask *mlx.Array) *mlx.Array {
	n, slots := int32(query.Dim(0)), int32(toPool.Dim(1))
	heads, headDim := v.Adapter.NumAttentionHeads, v.Adapter.HeadDim
	q := v.PoolingQuery.Forward(query).Reshape(int(n), 1, int(heads), int(headDim)).Transpose(0, 2, 1, 3).AsType(mlx.DTypeFloat32)
	k := v.PoolingKey.Forward(toPool).Reshape(int(n), int(slots), int(heads), int(headDim)).Transpose(0, 2, 1, 3).AsType(mlx.DTypeFloat32)
	value := v.PoolingValue.Forward(toPool).Reshape(int(n), int(slots), int(heads), int(headDim)).Transpose(0, 2, 1, 3).AsType(mlx.DTypeFloat32)
	scale := float32(1 / math.Sqrt(float64(headDim)))
	weights := q.Matmul(k.Transpose(0, 1, 3, 2)).Multiply(mlx.FromValue(scale))
	finiteMin := mlx.FromValue(float32(-math.MaxFloat32))
	weights = mlx.Where(mask.Reshape(int(n), 1, 1, int(slots)), weights, finiteMin)
	weights = mlx.SoftmaxAxis(weights, -1, true)
	out := weights.Matmul(value).Transpose(0, 2, 1, 3)
	out = mlx.Contiguous(out, false).Reshape(int(n), 1, int(heads*headDim)).AsType(query.DType())
	return out
}

func (l *VisionLayer) Forward(x *mlx.Array, cfg *VisionConfig) *mlx.Array {
	attention := l.Attention.Forward(l.AttentionNorm.Forward(x), cfg)
	x = x.Add(attention)
	return x.Add(l.FeedForward.Forward(l.FeedForwardNorm.Forward(x)))
}

func (a *VisionAttention) Forward(x *mlx.Array, cfg *VisionConfig) *mlx.Array {
	B, N := int32(x.Dim(0)), int32(x.Dim(1))
	split := func(input *mlx.Array) *mlx.Array {
		return input.Reshape(int(B), int(N), int(cfg.NumAttentionHeads), int(cfg.HeadDim)).Transpose(0, 2, 1, 3).AsType(mlx.DTypeFloat32)
	}
	q, k, v := split(a.Query.Forward(x)), split(a.Key.Forward(x)), split(a.Value.Forward(x))
	scale := float32(1 / math.Sqrt(float64(cfg.HeadDim)))
	out := mlx.FastScaledDotProductAttention(q, k, v, scale, mlx.FastSDPANoWindow, "", nil)
	out = mlx.Contiguous(out.Transpose(0, 2, 1, 3), false).Reshape(int(B), int(N), int(cfg.NumAttentionHeads*cfg.HeadDim))
	return a.Output.Forward(out.AsType(x.DType()))
}

func (f *VisionFeedForward) Forward(x *mlx.Array) *mlx.Array {
	return f.Output.Forward(mlx.GELUApprox(f.Input.Forward(x)))
}
