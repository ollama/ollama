package nemochonk

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

const visionNormEps = 1e-5

type visionConfig struct {
	ImageToken   int32   `json:"image_token_id"`
	BreakToken   int32   `json:"image_break_token_id"`
	EndToken     int32   `json:"image_end_token_id"`
	Width        int     `json:"hidden_size"`
	Layers       int     `json:"num_hidden_layers"`
	Heads        int     `json:"num_attention_heads"`
	Channels     int     `json:"num_channels"`
	Patch        int     `json:"patch_size"`
	Merge        int     `json:"spatial_merge_size"`
	MaxImageSize int     `json:"max_image_size"`
	RopeTheta    float64 `json:"rope_theta"`
	Projector    string  `json:"mm_projector_id"`
	PreNorm      bool    `json:"add_pre_mm_projector_layer_norm"`
	AdapterBias  bool    `json:"adapter_bias"`
	TanhGELU     bool    `json:"projector_gelu_tanh_approximate"`
}

func (c *visionConfig) validate(vocab int32) error {
	if c.Width <= 0 || c.Layers <= 0 || c.Heads <= 0 || c.Width%c.Heads != 0 || (c.Width/c.Heads)%4 != 0 ||
		c.Patch <= 0 || c.Merge <= 0 || c.MaxImageSize <= 0 || c.RopeTheta <= 0 {
		return fmt.Errorf("nemochonk: invalid vision dimensions")
	}
	if c.Channels != 3 || c.Projector != "patch_merge" || !c.PreNorm || c.AdapterBias {
		return fmt.Errorf("nemochonk: unsupported vision config %+v", *c)
	}
	for _, id := range []int32{c.ImageToken, c.BreakToken, c.EndToken} {
		if id <= 0 || id >= vocab {
			return fmt.Errorf("nemochonk: image token %d is outside the vocabulary", id)
		}
	}
	return nil
}

// imageGrid is an image's size in tokens.
type imageGrid struct{ rows, cols int }

type visionEncoder struct {
	cfg *visionConfig

	Patch     *nn.Linear
	PreNorm   *nn.RMSNorm
	Layers    []*visionLayer
	MergeNorm *nn.RMSNorm
	Merger    nn.LinearLayer
	In, Out   nn.LinearLayer
}

type visionLayer struct {
	AttentionNorm, FFNNorm *nn.RMSNorm
	WQ, WK, WV, WO         nn.LinearLayer
	Gate, Up, Down         nn.LinearLayer
}

func (l *loader) vision(cfg *visionConfig) *visionEncoder {
	norm := func(name string) *nn.RMSNorm { return nn.NewRMSNorm(l.tensor(name), visionNormEps) }
	v := &visionEncoder{
		cfg:       cfg,
		PreNorm:   norm("vision_encoder.ln_pre.weight"),
		Layers:    make([]*visionLayer, cfg.Layers),
		MergeNorm: norm("pre_mm_projector_norm.weight"),
		Merger:    l.linear("patch_merger.merging_layer"),
		In:        l.linear("vision_language_adapter.w_in"),
		Out:       l.linear("vision_language_adapter.w_out"),
	}
	if patch := l.tensor("vision_encoder.patch_conv.weight"); patch != nil {
		if patch.NumDims() != 4 || patch.Dim(0) != cfg.Width || patch.Dim(1) != cfg.Channels || patch.Dim(2) != cfg.Patch || patch.Dim(3) != cfg.Patch {
			l.err = fmt.Errorf("vision_encoder.patch_conv.weight has shape %v", patch.Dims())
			return nil
		}
		v.Patch = nn.NewLinear(patch.Reshape(cfg.Width, -1), nil)
	}
	for i := range v.Layers {
		p := fmt.Sprintf("vision_encoder.transformer.layers.%d", i)
		v.Layers[i] = &visionLayer{
			AttentionNorm: norm(p + ".attention_norm.weight"),
			FFNNorm:       norm(p + ".ffn_norm.weight"),
			WQ:            l.linear(p + ".attention.wq"),
			WK:            l.linear(p + ".attention.wk"),
			WV:            l.linear(p + ".attention.wv"),
			WO:            l.linear(p + ".attention.wo"),
			Gate:          l.linear(p + ".feed_forward.w1"),
			Down:          l.linear(p + ".feed_forward.w2"),
			Up:            l.linear(p + ".feed_forward.w3"),
		}
	}
	return v
}

// encode maps [rows*merge * cols*merge, 3*patch*patch] pixel patches to
// [rows*cols, dim] token features. Activations stay in FP32, since BF16
// rounding builds up through the tower.
func (v *visionEncoder) encode(patches *mlx.Array, grid imageGrid) *mlx.Array {
	c := v.cfg
	x := v.PreNorm.Forward(v.Patch.Forward(patches), 0)
	cos, sin := visionPhases(grid.rows*c.Merge, grid.cols*c.Merge, c.Width/c.Heads, c.RopeTheta)
	for _, layer := range v.Layers {
		x = layer.forward(x, cos, sin, c.Heads)
	}
	x = v.MergeNorm.Forward(x, 0)
	x = x.Reshape(grid.rows, c.Merge, grid.cols, c.Merge, c.Width).Transpose(0, 2, 4, 1, 3)
	x = v.In.Forward(v.Merger.Forward(x.Reshape(grid.rows*grid.cols, c.Width*c.Merge*c.Merge)))
	gelu := mlx.GELU
	if c.TanhGELU {
		gelu = mlx.GELUApprox
	}
	return v.Out.Forward(gelu(x))
}

func (l *visionLayer) forward(x, cos, sin *mlx.Array, heads int) *mlx.Array {
	n, width := x.Dim(0), x.Dim(1)
	split := func(proj nn.LinearLayer, in *mlx.Array) *mlx.Array {
		return proj.Forward(in).Reshape(1, n, heads, width/heads).Transpose(0, 2, 1, 3)
	}
	in := l.AttentionNorm.Forward(x, 0)
	q, k := rotateVision(split(l.WQ, in), cos, sin), rotateVision(split(l.WK, in), cos, sin)
	scale := float32(1 / math.Sqrt(float64(width/heads)))
	out := mlx.FastScaledDotProductAttention(q, k, split(l.WV, in), scale, -1, "", nil)
	x = mlx.Add(x, l.WO.Forward(out.Transpose(0, 2, 1, 3).Reshape(n, width)))
	return mlx.Add(x, l.Down.Forward(nn.SwiGLU(l.Gate, l.Up, l.FFNNorm.Forward(x, 0))))
}

// visionPhases returns the [rows*cols, headDim/2, 1] rotations of a patch
// grid. The first half of the pairs turns with the row and the second with the
// column, at alternating frequencies.
func visionPhases(rows, cols, headDim int, theta float64) (cos, sin *mlx.Array) {
	quarter := headDim / 4
	angles := make([]float32, 0, rows*cols*2*quarter)
	for row := range rows {
		for col := range cols {
			for axis, pos := range [2]int{row, col} {
				for i := range quarter {
					angles = append(angles, float32(float64(pos)*math.Pow(theta, -float64(4*i+2*axis)/float64(headDim))))
				}
			}
		}
	}
	a := mlx.FromValues(angles, rows*cols, 2*quarter, 1)
	return mlx.Cos(a), mlx.Sin(a)
}

func rotateVision(x, cos, sin *mlx.Array) *mlx.Array {
	d := x.Dims()
	pairs := x.Reshape(d[0], d[1], d[2], d[3]/2, 2)
	re := pairs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1))
	im := pairs.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(1, 2))
	return mlx.Concatenate([]*mlx.Array{
		mlx.Sub(mlx.Mul(re, cos), mlx.Mul(im, sin)),
		mlx.Add(mlx.Mul(re, sin), mlx.Mul(im, cos)),
	}, -1).Reshape(d...)
}

func (m *Model) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	if m.Vision == nil {
		return nil, fmt.Errorf("nemochonk: this model was created without its vision encoder")
	}
	c := m.Vision.cfg
	result := &model.PreparedRequest{}
	for i, segment := range segments {
		if segment.Data == nil {
			result.Tokens = append(result.Tokens, segment.Tokens...)
			continue
		}
		if segment.Kind != "image" {
			return nil, fmt.Errorf("nemochonk: %q input is not supported", segment.Kind)
		}
		patches, grid, err := c.preprocess(segment.Data)
		if err != nil {
			return nil, err
		}
		start := len(result.Tokens)
		for range grid.rows {
			for range grid.cols {
				result.Tokens = append(result.Tokens, c.ImageToken)
			}
			result.Tokens = append(result.Tokens, c.BreakToken)
		}
		result.Tokens[len(result.Tokens)-1] = c.EndToken
		result.Items = append(result.Items, model.PreparedItem{
			Range: [2]int{start, len(result.Tokens)}, Source: i, Causal: true, Opaque: grid,
			MediaData: patches, Dims: []int{grid.rows * grid.cols * c.Merge * c.Merge, c.Channels * c.Patch * c.Patch},
		})
	}
	return result, nil
}

// EncodeMedia returns the embeddings of an image's whole token range: each
// row's features and then its break or end token.
func (m *Model) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	grid := item.Opaque.(imageGrid)
	features := m.Vision.encode(data, grid)
	ends := make([]int32, grid.rows)
	for i := range ends {
		ends[i] = m.Vision.cfg.BreakToken
	}
	ends[grid.rows-1] = m.Vision.cfg.EndToken
	breaks := m.Embed.Forward(mlx.FromValues(ends, grid.rows, 1))
	dim := features.Dim(1)
	rows := mlx.Concatenate([]*mlx.Array{features.Reshape(grid.rows, grid.cols, dim), breaks.AsType(features.DType())}, 1)
	return rows.Reshape(grid.rows*(grid.cols+1), dim)
}

// embed returns the input embeddings, with image features in place of image
// tokens. shift is how far InputIDs run ahead of the batch's positions.
func (m *Model) embed(b *batch.Batch, shift int) *mlx.Array {
	x := m.Embed.Forward(b.InputIDs)
	for _, item := range b.Media {
		if item.Features == nil {
			continue
		}
		offset := int(b.SeqOffsets[item.Seq]) + shift
		start := max(item.Pos, offset)
		end := min(item.Pos+item.Features.Dim(0), offset+int(b.SeqQueryLens[item.Seq]))
		if start >= end {
			continue
		}
		values := item.Features.Slice(mlx.Slice(start-item.Pos, end-item.Pos), mlx.Slice()).AsType(x.DType())
		x = x.SliceUpdate(mlx.ExpandDims(values, 0), mlx.Slice(item.Seq, item.Seq+1), mlx.Slice(start-offset, end-offset), mlx.Slice())
	}
	return x
}
