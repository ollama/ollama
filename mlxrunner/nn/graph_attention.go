package nn

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// AttentionDispatch describes a resolved call without running attention.
type AttentionDispatch struct {
	Mode             string
	Window           int
	Mask, QueryValid *mlx.Array
}

// ResolveAttentionMask shares the ordinary attention mask and memoization policy.
func (h *KVHistory) ResolveAttentionMask(b *batch.Batch, logical AttentionMask) (AttentionDispatch, error) {
	if h == nil || h.rows != nil || h.k == nil || h.v == nil || b == nil || b.InputIDs == nil {
		return AttentionDispatch{}, fmt.Errorf("attention mask requires a rectangular history and query batch")
	}
	inputs := dispatchInputs{batch: b, mask: logical, applier: h.applier, K: h.k.Dim(2), dtype: h.k.DType()}
	var d sdpaDispatch
	if cached, ok := b.Memo.Get(inputs); ok {
		d = cached.(sdpaDispatch)
	} else {
		d = inputs.resolve()
		b.Memo.Put(inputs, d)
	}
	return AttentionDispatch{Mode: d.mode, Window: d.window, Mask: d.arr, QueryValid: d.queryValid}, nil
}
