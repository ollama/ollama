package molmo3

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Layer is a Molmo 3 decoder block.
type Layer struct {
	Attention     *Attention
	MLP           *MLP
	AttentionNorm *nn.RMSNorm
	MLPNorm       *nn.RMSNorm
}

// Attention holds the fused QKV projection and output projection.
type Attention struct {
	AttProj nn.LinearLayer
	OProj   nn.LinearLayer
	QNorm   *nn.RMSNorm
	KNorm   *nn.RMSNorm
}

// MLP holds the fused gate/up projection and output projection.
type MLP struct {
	FFProj nn.LinearLayer
	FFOut  nn.LinearLayer
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	cfg := &m.Config.TextConfig
	required := func(name string) (*mlx.Array, error) {
		weight := tensors[name]
		if weight == nil {
			return nil, fmt.Errorf("missing weight: %s", name)
		}
		return weight, nil
	}
	base, err := required("model.transformer.wte.embedding")
	if err != nil {
		return err
	}
	special, err := required("model.transformer.wte.new_embedding")
	if err != nil {
		return err
	}
	m.EmbedTokens = nn.NewEmbedding(mlx.Concatenate([]*mlx.Array{base, special}, 0))
	norm, err := required("model.transformer.ln_f.weight")
	if err != nil {
		return err
	}
	m.Norm = nn.NewRMSNorm(norm, cfg.RMSNormEps)

	linears := model.NewLinearFactory(tensors, m.quantGroupSize, m.quantBits, m.quantMode, m.tensorQuant)
	m.LMHead = linears.Make("lm_head")
	if m.LMHead == nil {
		return fmt.Errorf("missing weight: lm_head.weight")
	}
	for i, layer := range m.Layers {
		prefix := fmt.Sprintf("model.transformer.blocks.%d", i)
		attentionNorm, err := required(prefix + ".attn_norm.weight")
		if err != nil {
			return err
		}
		mlpNorm, err := required(prefix + ".ff_norm.weight")
		if err != nil {
			return err
		}
		qNorm, err := required(prefix + ".q_norm.weight")
		if err != nil {
			return err
		}
		kNorm, err := required(prefix + ".k_norm.weight")
		if err != nil {
			return err
		}
		layer.AttentionNorm = nn.NewRMSNorm(attentionNorm, cfg.RMSNormEps)
		layer.MLPNorm = nn.NewRMSNorm(mlpNorm, cfg.RMSNormEps)
		layer.Attention = &Attention{
			AttProj: linears.Make(prefix + ".att_proj"),
			OProj:   linears.Make(prefix + ".attn_out"),
			QNorm:   nn.NewRMSNorm(qNorm, cfg.RMSNormEps),
			KNorm:   nn.NewRMSNorm(kNorm, cfg.RMSNormEps),
		}
		layer.MLP = &MLP{
			FFProj: linears.Make(prefix + ".ff_proj"),
			FFOut:  linears.Make(prefix + ".ff_out"),
		}
		if layer.Attention.AttProj == nil || layer.Attention.OProj == nil {
			return fmt.Errorf("layer %d: missing attention projection", i)
		}
		if layer.MLP.FFProj == nil || layer.MLP.FFOut == nil {
			return fmt.Errorf("layer %d: missing feed-forward projection", i)
		}
	}
	if m.Vision != nil {
		if err := m.Vision.LoadWeights(tensors); err != nil {
			return err
		}
	}
	if m.GroundingHead != nil {
		if err := m.GroundingHead.load(tensors, cfg.RMSNormEps); err != nil {
			return err
		}
		if err := m.Vision.loadGrounding(tensors); err != nil {
			return err
		}
	}
	bias := make([]float32, cfg.VocabSize)
	end := make([]bool, cfg.VocabSize)
	suppress := false
	for _, id := range []int32{
		m.Config.PointPatchID, m.Config.PointSubpatchID, m.Config.PointLocID,
		m.Config.SegMaskID, m.Config.CenterPatchID, m.Config.CorrespondingPatchID,
	} {
		if id > 0 && id < cfg.VocabSize {
			bias[id] = float32(math.Inf(-1))
			end[id] = true
			suppress = true
		}
	}
	if suppress {
		m.SuppressLogitBias = mlx.FromValues(bias, 1, 1, int(cfg.VocabSize))
		if eos := m.tok.EOS(); eos >= 0 && eos < cfg.VocabSize {
			end[eos] = true
			m.EndMask = mlx.FromValues(end, 1, 1, int(cfg.VocabSize))
		}
	}
	return nil
}

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, positions *mlx.Array, cfg *TextConfig, mask nn.AttentionMask) *mlx.Array {
	h := mlx.Add(x, l.Attention.Forward(l.AttentionNorm.Forward(x, cfg.RMSNormEps), b, c, positions, cfg, mask))
	return mlx.Add(h, l.MLP.Forward(l.MLPNorm.Forward(h, cfg.RMSNormEps), cfg))
}

func (a *Attention) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, positions *mlx.Array, cfg *TextConfig, mask nn.AttentionMask) *mlx.Array {
	B, L := int32(x.Dim(0)), int32(x.Dim(1))
	qSize := cfg.NumAttentionHeads * cfg.HeadDim
	kvSize := cfg.NumKeyValueHeads * cfg.HeadDim
	projected := a.AttProj.Forward(x)
	q := mlx.Contiguous(projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(qSize))), false)
	k := mlx.Contiguous(projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(int(qSize), int(qSize+kvSize))), false)
	v := mlx.Contiguous(projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(int(qSize+kvSize), mlx.End)), false)
	q = a.QNorm.Forward(mlx.Reshape(q, B, L, cfg.NumAttentionHeads, cfg.HeadDim), cfg.RMSNormEps)
	k = a.KNorm.Forward(mlx.Reshape(k, B, L, cfg.NumKeyValueHeads, cfg.HeadDim), cfg.RMSNormEps)
	q = mlx.Transpose(q, 0, 2, 1, 3)
	k = mlx.Transpose(k, 0, 2, 1, 3)
	v = mlx.Transpose(mlx.Reshape(v, B, L, cfg.NumKeyValueHeads, cfg.HeadDim), 0, 2, 1, 3)
	theta := cfg.RopeParameters.RopeTheta
	q = mlx.RoPEWithFreqs(q, int(cfg.HeadDim), false, theta, 1, positions, nil)
	k = mlx.RoPEWithFreqs(k, int(cfg.HeadDim), false, theta, 1, positions, nil)

	var kv nn.SDPAOption
	if c != nil {
		kv = nn.WithKVHistory(c.(cache.Attention).Update(b, k, v))
	} else {
		kv = nn.WithKV(k, v, b.SeqQueryLens)
	}
	scale := float32(1 / math.Sqrt(float64(cfg.HeadDim)))
	out := nn.ScaledDotProductAttention(b, q, scale, kv, nn.WithMask(mask))
	out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, qSize)
	return a.OProj.Forward(out)
}

func (m *MLP) Forward(x *mlx.Array, cfg *TextConfig) *mlx.Array {
	projected := m.FFProj.Forward(x)
	width := int(cfg.IntermediateSize)
	h := projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, width))
	gate := projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(width, mlx.End))
	return m.FFOut.Forward(mlx.SwiGLU(gate, h))
}
