package inkling2

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/lora"
)

// ParseAdapterLayout validates an Inkling 2 Mini config without loading its weights.
func ParseAdapterLayout(data []byte) (lora.Layout, error) {
	var cfg struct {
		Architectures []string   `json:"architectures"`
		Text          textConfig `json:"text_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	if len(cfg.Architectures) == 0 || cfg.Architectures[0] != loopArchitecture {
		return nil, fmt.Errorf("unsupported MLX LoRA base: expected Inkling 2 Mini")
	}
	c := cfg.Text
	if err := c.validate(); err != nil {
		return nil, err
	}
	if err := c.checkArchitecture(cfg.Architectures); err != nil {
		return nil, err
	}
	if _, err := c.executionPlan(); err != nil {
		return nil, err
	}
	return c.adapterLayout(), nil
}

func (m *targetModel) AdapterLayout() lora.Layout {
	if m.config.Loop == nil {
		return nil
	}
	return m.config.adapterLayout()
}

func (c textConfig) adapterLayout() lora.Layout {
	layout := lora.Layout{"language_model.lm_head": {Input: c.HiddenSize, Output: c.VocabSize, OutputLimit: c.UnpaddedVocab}}
	for i := range c.NumLayers {
		heads, kvHeads, dim := c.Heads, c.KVHeads, c.HeadDim
		if slices.Contains(c.LocalLayers, i) {
			heads, kvHeads, dim = c.LocalHeads, c.LocalKVHeads, c.LocalHeadDim
		}
		prefix := fmt.Sprintf("language_model.layers.%d.", i)
		attn := prefix + "attn."
		layout[attn+"wq_du"] = lora.Projection{Input: c.HiddenSize, Output: heads * dim}
		layout[attn+"gate_attn"] = layout[attn+"wq_du"]
		layout[attn+"wr_du"] = lora.Projection{Input: c.HiddenSize, Output: heads * c.RelativeDim}
		layout[attn+"wk_dv"] = lora.Projection{Input: c.HiddenSize, Output: kvHeads * dim}
		layout[attn+"wv_dv"] = layout[attn+"wk_dv"]
		layout[attn+"wo_ud"] = lora.Projection{Input: heads * dim, Output: c.HiddenSize}
		up := lora.Projection{Input: c.HiddenSize, Output: c.ExpertWidth, Experts: c.Experts}
		layout[prefix+"mlp.experts.w1"] = up
		layout[prefix+"mlp.experts.w3"] = up
		layout[prefix+"mlp.experts.w2"] = lora.Projection{Input: c.ExpertWidth, Output: c.HiddenSize, Experts: c.Experts}
	}
	return layout
}

type (
	attentionLoRA struct{ query, relative, gate, key, value *lora.Factors }
	expertLoRA    struct{ gate, up, down *lora.Factors }
)

func (m *targetModel) WithAdapter(factors map[string]*lora.Factors) model.Model {
	view := *m
	view.Layers = slices.Clone(m.Layers)
	view.headLoRA = factors["language_model.lm_head"]
	for i := range view.Layers {
		prefix := fmt.Sprintf("language_model.layers.%d.", i)
		attn := prefix + "attn."
		a := &view.Layers[i].Attention
		proj := attentionLoRA{
			query:    factors[attn+"wq_du"],
			relative: factors[attn+"wr_du"],
			gate:     factors[attn+"gate_attn"],
			key:      factors[attn+"wk_dv"],
			value:    factors[attn+"wv_dv"],
		}
		if proj != (attentionLoRA{}) {
			a.lora = &proj
		}
		a.outputLoRA = factors[attn+"wo_ud"]
		exp := prefix + "mlp.experts."
		ffn := expertLoRA{gate: factors[exp+"w1"], up: factors[exp+"w3"], down: factors[exp+"w2"]}
		if ffn != (expertLoRA{}) {
			view.Layers[i].FeedForward.lora = &ffn
		}
	}
	return &view
}

// Match single-token reduction order during verification. Rounding can change expert routing.
func projectLoRA(x, transposed *mlx.Array) *mlx.Array {
	return transposed.Transpose(1, 0).Matmul(x.ExpandDims(-1)).Squeeze(-1)
}

func addLoRA(f *lora.Factors, base, input *mlx.Array) *mlx.Array {
	if f == nil || input.Dim(1) > shortTargetRows {
		return f.Add(base, input)
	}
	low := projectLoRA(input.AsType(f.AT.DType()), f.AT)
	delta := projectLoRA(low, f.BT)
	return base.AsType(mlx.DTypeFloat32).Add(mlx.MulScalar(delta, f.Scale)).AsType(base.DType())
}

func (a selfAttention) project(qInput, kInput, vInput *mlx.Array) (q, k, v *mlx.Array) {
	q, k, v = a.projectBase(qInput, kInput, vInput)
	l := a.lora
	if l == nil {
		return
	}
	w, r, kv := a.heads*a.headDim, a.heads*a.PositionProjection.Dim(0), a.kvHeads*a.headDim
	if l.query != nil || l.relative != nil || l.gate != nil {
		q = mlx.Concatenate([]*mlx.Array{
			addLoRA(l.query, columns(q, 0, w), qInput),
			addLoRA(l.relative, columns(q, w, w+r), qInput),
			addLoRA(l.gate, columns(q, w+r, 2*w+r), qInput),
			columns(q, 2*w+r, 2*w+r+a.heads),
		}, -1)
	} else if q.Dim(-1) != a.QueryRows.Weight.Dim(0) {
		// The fused input convolution reads K and V from a full stacked Q.
		// Return only Q so attention consumes the adapted K and V below.
		q = columns(q, 0, a.QueryRows.Weight.Dim(0))
	}
	applyKV := func(base, input *mlx.Array, f *lora.Factors) *mlx.Array {
		if f == nil {
			return base
		}
		prefix := addLoRA(f, columns(base, 0, kv), input)
		if tail := columns(base, kv, base.Dim(-1)); tail != nil {
			return mlx.Concatenate([]*mlx.Array{prefix, tail}, -1)
		}
		return prefix
	}
	return q, applyKV(k, kInput, l.key), applyKV(v, vInput, l.value)
}

// The exported bank can share A or B across experts. Apply each expert's
// factors before the routing-weighted outputs are summed.
func addExpert(base, input, indices *mlx.Array, f *lora.Factors) *mlx.Array {
	if f == nil {
		return base
	}
	multiply := func(x, w *mlx.Array) *mlx.Array {
		if w.NumDims() == 2 {
			if x.Dim(0) <= shortTargetRows {
				return projectLoRA(x, w)
			}
			return x.Matmul(w)
		}
		return mlx.GatherMM(x, w, nil, indices, false)
	}
	delta := multiply(multiply(input.AsType(f.AT.DType()), f.AT), f.BT)
	return base.Add(mlx.MulScalar(delta, f.Scale))
}

func (e routedExperts) combineLoRA(flat, indices, scores *mlx.Array) *mlx.Array {
	x := flat.ExpandDims(1).ExpandDims(1)
	gate, up := splitGateUp(e.GateUp.project(x, indices).AsType(mlx.DTypeFloat32))
	gate = addExpert(gate, x, indices, e.lora.gate)
	up = addExpert(up, x, indices, e.lora.up)
	weighted := weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, flat.DType())
	down := addExpert(e.Down.project(weighted, indices).AsType(mlx.DTypeFloat32), weighted, indices, e.lora.down)
	return mlx.Sum(down.Squeeze(2), 1, false).AsType(flat.DType())
}
