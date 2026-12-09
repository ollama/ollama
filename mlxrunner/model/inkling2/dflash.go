package inkling2

import (
	"os"
	"slices"

	"github.com/ollama/ollama/mlx"
)

// The methods below let a DFlash draft (model/dflash) run on this target.

// TokenEmbeddings returns the normalized token rows the first visit reads;
// DFlash drafts embed their anchor and mask rows the same way.
func (m *targetModel) TokenEmbeddings(ids *mlx.Array) *mlx.Array {
	if os.Getenv("INK_DRAFT_RAWEMB") != "" { // PROBE: raw table rows, no embed_norm
		return m.Embed.Forward(ids)
	}
	return m.embedTokens(ids)
}

// RawLogits projects onto the unpadded vocabulary without the final softcap.
func (m *targetModel) RawLogits(hidden *mlx.Array) *mlx.Array {
	if logits := m.draftHead2(hidden); logits != nil && os.Getenv("INK_DRAFT_EXACTHEAD") == "" { // PROBE
		return logits
	}
	if logits := m.shortVocabularyProjection(hidden); logits != nil {
		return logits
	}
	if m.fp32Output {
		hidden = hidden.AsType(mlx.DTypeFloat32)
	}
	return projectTarget(m.Output, hidden).AsType(mlx.DTypeFloat32)
}

// SetAuxHiddenLayers taps the residual stream entering each listed visit, as
// Inkling's own drafter does; a tap at NumLayers reads the final norm.
func (m *targetModel) SetAuxHiddenLayers(layers []int) {
	m.draftTaps = slices.Clone(layers)
	if probeTapOffset != 0 { // PROBE: shift inner taps
		for i, l := range m.draftTaps {
			if l < len(m.plan) {
				m.draftTaps[i] = l + probeTapOffset
			}
		}
	}
}

// NumLayers counts layer visits, the unit draft taps index.
func (m *targetModel) NumLayers() int {
	return len(m.plan)
}

// FinalNormTap reports that a tap at NumLayers reads the final norm's output.
func (m *targetModel) FinalNormTap() bool {
	return true
}

// SetDraftSelectorTopK receives the attached DFlash2 drafter's selector
// top-k: the two-stage draft head must leave every token the selector can
// choose above -inf, so its k is the selector's, not a constant.
func (m *targetModel) SetDraftSelectorTopK(topK int) {
	m.draftSelectorK = topK
}

// DraftTopKIndices gives the DFlash2 selector the sharded top-k kernel:
// indices [..., k] of each row's k largest logits, or nil.
func (m *targetModel) DraftTopKIndices(logits *mlx.Array, k int) *mlx.Array {
	_, indices := topKFast(logits, k)
	if indices == nil {
		return nil
	}
	shape := logits.Dims()
	shape[len(shape)-1] = k
	return indices.Reshape(shape...)
}

// AdaptiveDraftDepth reports that this target wants every draft verified in
// full: each extra verify row routes to more experts, so DFlash2's fixed
// seven-proposal depth with the confidence cut measures better than an
// adaptive prefix.
func (m *targetModel) AdaptiveDraftDepth() bool {
	return false
}
