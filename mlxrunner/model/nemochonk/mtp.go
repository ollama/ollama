package nemochonk

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

var (
	_ model.SelfDraft  = (*Model)(nil)
	_ model.DraftModel = (*mtpDraft)(nil)
)

// mtpHead is the multi-token prediction head. Each draft step fuses the next
// token's embedding with the previous hidden state (the target's final hidden
// for the first step, the head's own output after), then runs one sparse MQA
// + MoE layer on a plain residual.
type mtpHead struct {
	NormE, NormH *nn.RMSNorm
	Input        nn.LinearLayer // [2*dim] -> dim, embedding first
	Norm         *nn.RMSNorm

	AttnNorm  *nn.RMSNorm
	Attention *sparseMQA
	FFNNorm   *nn.RMSNorm
	MoE       *shortcutMoE
}

func (h *mtpHead) forward(b *batch.Batch, emb, hidden *mlx.Array, c cache.Layer, cfg *Config) *mlx.Array {
	x := h.Input.Forward(mlx.Concatenate([]*mlx.Array{h.NormE.Forward(emb, cfg.NormEps), h.NormH.Forward(hidden, cfg.NormEps)}, -1))
	// A shortcut MoE's routed experts read the layer input; otherwise they
	// read the post-attention residual, like the shared expert.
	var routedIn *mlx.Array
	if h.MoE.ShortcutNorm != nil {
		routedIn = h.MoE.ShortcutNorm.Forward(x, cfg.NormEps)
	}
	x = mlx.Add(x, h.Attention.Forward(b, h.AttnNorm.Forward(x, cfg.NormEps), c, cfg))
	ffnIn := h.FFNNorm.Forward(x, cfg.NormEps)
	if routedIn == nil {
		routedIn = ffnIn
	}
	x = mlx.Add(x, h.MoE.Forward(routedIn, ffnIn, cfg))
	return h.Norm.Forward(x, cfg.NormEps)
}

// mtpDraft is the Model viewed as its own MTP drafter.
type mtpDraft Model

// SelfDraft returns the drafting view, or nil without an MTP head.
func (m *Model) SelfDraft() model.DraftModel {
	if m.MTP == nil {
		return nil
	}
	return (*mtpDraft)(m)
}

// LoadWeights does nothing: the head loads with the target.
func (m *mtpDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (m *mtpDraft) Unembed(x *mlx.Array) *mlx.Array { return (*Model)(m).Unembed(x) }

func (m *mtpDraft) NewCaches() []cache.Cache { return []cache.Cache{cache.NewKVCache()} }

// Forward runs one draft step. b.InputIDs holds the look-ahead tokens and
// b.Hidden the hidden state they condition on; the output seeds the next step.
func (m *mtpDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	var c cache.Layer
	if len(draftCaches) > 0 {
		c = draftCaches[0]
	}
	hidden = m.MTP.forward(b, m.Embed.Forward(b.InputIDs), b.Hidden, c, m.cfg)
	return hidden, hidden
}
