package inkling2

import (
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

// The methods below let a DFlash draft (model/dflash) run on this target.

// TokenEmbeddings returns the normalized token rows the first visit reads;
// DFlash drafts embed their anchor and mask rows the same way.
func (m *targetModel) TokenEmbeddings(ids *mlx.Array) *mlx.Array {
	return m.embedTokens(ids)
}

// RawLogits projects onto the unpadded vocabulary without the final softcap.
func (m *targetModel) RawLogits(hidden *mlx.Array) *mlx.Array {
	if logits := m.draftHead2(hidden); logits != nil {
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

// AdaptiveDraftDepth reports that this target wants every draft verified in
// full: each extra verify row routes to more experts, so DFlash2's fixed
// seven-proposal depth with the confidence cut measures better than an
// adaptive prefix.
func (m *targetModel) AdaptiveDraftDepth() bool {
	return false
}

// DraftAttentionKeyBucket reduces the number of CUDA graph shapes the
// Inkling draft uses on Spark. Keep the tuned range specific to this draft.
func (*targetModel) DraftAttentionKeyBucket(shape model.DraftAttentionShape) (minKeys, multiple int) {
	if shape != (model.DraftAttentionShape{
		HiddenSize: 2304, Layers: 5, QueryHeads: 32, KVHeads: 8,
		HeadDim: 128, SlidingWindow: 2048, BlockSize: 8,
	}) || !mlx.CUDAIsAvailable() || mlx.MetalIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
		return 0, 0
	}
	return 128, 256
}

// PreferPlainDecodeBatch opts this target into ordinary shared decode when
// fixed-depth DFlash verification costs more than ordinary decoding on Spark.
// Its isolated request path keeps the fixed draft and confidence cut.
func (*targetModel) PreferPlainDecodeBatch() bool {
	return mlx.KernelArchitecture() == "sm_121"
}
