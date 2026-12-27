package dflash

import "github.com/ollama/ollama/mlxrunner/model/qwen4_exp"

// qwen4_exp's model is a Qwen4 draft target. The assertion lives beside the
// interface so it tracks the real requirement instead of a local copy.
var _ draftTarget = (*qwen4_exp.Model)(nil)

// Its hyper-connection residual differs from the next layer's input, so it
// must honor drafts trained on layer inputs.
var _ layerInputTapper = (*qwen4_exp.Model)(nil)

// It is a MoE target, so it opts into the block draft's depth policy, which
// model2.AdaptiveDraftDepth reads from the target.
var _ interface{ AdaptiveDraftDepth() bool } = (*qwen4_exp.Model)(nil)
