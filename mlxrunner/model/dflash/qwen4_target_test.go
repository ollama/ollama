package dflash

import "github.com/ollama/ollama/mlxrunner/model/qwen4_exp"

// qwen4_exp's model is a Qwen4 draft target. The assertion lives beside the
// interface so it tracks the real requirement instead of a local copy.
var _ draftTarget = (*qwen4_exp.Model)(nil)
