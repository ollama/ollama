// Package nemotrondecision implements NVIDIA's bidirectional Ministral 3
// decision model. It scores label tokens, without autoregressive generation.
package nemotrondecision

import (
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/llama"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() { model.Register("NemotronForDecision", newModel) }

func newModel(root *model.Root) (model.Model, error) {
	data, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, err
	}
	sidecar, err := root.Manifest.ReadConfig("decision.json")
	if err != nil {
		return nil, err
	}
	c, err := parseConfig(data, sidecar)
	if err != nil {
		return nil, err
	}
	tok, err := root.LoadTokenizer(data)
	if err != nil {
		return nil, err
	}
	c.QuantGroupSize, c.QuantBits, c.QuantMode, c.TensorQuant = root.Quantization()
	m := &Model{
		Model:    &llama.Model{Config: &c.Config, Layers: make([]*llama.Layer, c.NumHiddenLayers)},
		window:   c.Rope.OriginalMaxPositionEmbeddings,
		beta:     c.Rope.Beta,
		tok:      tok,
		decision: c.decisionConfig,
	}
	if err := m.initLabels(); err != nil {
		return nil, err
	}
	freqs, scale := nn.BuildYarnRopeFreqs(int(c.HeadDim), c.RopeTheta, &c.Rope.RopeParameters)
	m.RopeFreqs = freqs
	m.Scale *= scale * scale
	return m, nil
}

// Model reuses the Llama weights and MLP, but not causal attention or KV state.
type Model struct {
	*llama.Model
	tok       *tokenizer.Tokenizer
	decision  decisionConfig
	labelIDs  map[string][]int32
	RopeFreqs *mlx.Array
	window    int32
	beta      float32
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	// Llama's fallback to tied embeddings is not valid for this head.
	for _, name := range []string{"lm_head.weight", "model.embed_tokens.weight"} {
		w := tensors[name]
		if w == nil {
			return fmt.Errorf("missing Nemotron decision %s", name)
		}
		rows := int(m.VocabSize)
		if name == "model.embed_tokens.weight" && m.tok != nil {
			rows = max(rows, m.tok.VocabSize())
		}
		// Quantization packs columns, not token rows.
		if dims := w.Dims(); len(dims) != 2 || dims[0] < rows {
			return fmt.Errorf("invalid Nemotron decision %s shape %v: want a matrix with at least %d rows", name, dims, rows)
		}
	}
	return m.Model.LoadWeights(tensors)
}

// The state reads the question too. Changing the question invalidates every row.
func (m *Model) NewCaches() []cache.Cache { return nil }

func (m *Model) attention(a *llama.Attention, x *mlx.Array, b *batch.Batch, offsets, gain *mlx.Array) *mlx.Array {
	rows, length := b.Rows()
	project := func(w nn.LinearLayer, heads int32) *mlx.Array {
		return mlx.Transpose(mlx.Reshape(w.Forward(x), int32(rows), int32(length), heads, m.HeadDim), 0, 2, 1, 3)
	}
	rotate := func(x *mlx.Array) *mlx.Array {
		return mlx.RoPEWithFreqs(x, int(m.HeadDim), false, m.RopeTheta, 1, offsets, m.RopeFreqs)
	}
	q := rotate(project(a.QProj, m.NumAttentionHeads))
	if gain != nil {
		q = mlx.Mul(q, gain)
	}
	k := rotate(project(a.KProj, m.NumKeyValueHeads))
	v := project(a.VProj, m.NumKeyValueHeads)
	// The only mask is the runner's padding mask, including for unequal rows.
	out := nn.ScaledDotProductAttention(b, q, m.Scale, nn.WithKV(k, v, b.SeqQueryLens))
	return a.OProj.Forward(mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), int32(rows), int32(length), m.NumAttentionHeads*m.HeadDim))
}

// Ministral 3 scales rotated queries at multiples of the original context.
// The gain is shared across heads and layers and is one for short reads.
func (m *Model) queryGain(offsets []int32, length int, dtype mlx.DType) *mlx.Array {
	if m.beta == 0 || int(slices.Max(offsets))+length <= int(m.window) {
		return nil
	}
	gains := make([]float32, len(offsets)*length)
	for row, offset := range offsets {
		for i := range length {
			bucket := (int(offset) + i) / int(m.window)
			gains[row*length+i] = 1 + m.beta*float32(math.Log1p(float64(bucket)))
		}
	}
	return mlx.FromValues(gains, len(offsets), 1, length, 1).AsType(dtype)
}

func (m *Model) Forward(b *batch.Batch, _ []cache.Layer) (*mlx.Array, *mlx.Array) {
	_, length := b.Rows()
	offsets := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))
	h := m.EmbedTokens.Forward(b.InputIDs)
	gain := m.queryGain(b.SeqOffsets, length, h.DType())
	// ScopedEval returns each residual to the caller's scope. Own just the
	// current one so long reads don't retain a full sequence per layer.
	var residual *mlx.Scope
	if length >= 4096 {
		residual = mlx.NewScope()
		defer residual.Close()
		residual.Attach(h)
	}
	for _, l := range m.Layers {
		step := func() *mlx.Array {
			x := l.AttentionNorm.Forward(h, m.RMSNormEps)
			x = mlx.Add(h, m.attention(l.Attention, x, b, offsets, gain))
			return mlx.Add(x, l.MLP.Forward(l.MLPNorm.Forward(x, m.RMSNormEps)))
		}
		if residual != nil {
			next := mlx.ScopedEval(func() []*mlx.Array { return []*mlx.Array{step()} })[0]
			residual.Discard(h)
			residual.Attach(next)
			h = next
		} else {
			h = step()
		}
	}
	h = m.Norm.Forward(h, m.RMSNormEps)
	return h, h
}
