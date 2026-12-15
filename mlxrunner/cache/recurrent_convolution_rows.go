package cache

import (
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
)

// TryConvolutionRows applies an unpadded one-token convolution to the ordinary
// multi-owner recurrent view. apply borrows read-only history handles and must
// return one compact, independently allocated next history per row. A nil
// result declines without changing any owner. Delta state is unchanged.
func TryConvolutionRows(layer Layer, b *batch.Batch, inputType, outputType mlx.DType, apply func(history []*mlx.Array) (output *mlx.Array, next []*mlx.Array)) *mlx.Array {
	view, ok := layer.(*recurrentBatch)
	if !ok || view == nil || b == nil || b.InputIDs == nil || b.InputIDs.NumDims() != 2 || apply == nil {
		return nil
	}
	rows := len(view.rows)
	if rows < 2 || b.InputIDs.Dim(0) != rows || b.InputIDs.Dim(1) != 1 ||
		len(b.SeqOffsets) != rows || len(b.SeqQueryLens) != rows ||
		(len(b.Layout) != 0 && len(b.Layout) != rows) ||
		b.Hidden != nil {
		return nil
	}
	history := make([]*mlx.Array, rows)
	rowBatches := make([]*batch.Batch, rows)
	for i, row := range view.rows {
		owner := row.(*RecurrentCache) // The ordinary Batch constructor checked the concrete owner type.
		if b.SeqQueryLens[i] != 1 || b.SeqOffsets[i] <= 0 || owner.offset != int(b.SeqOffsets[i]) ||
			owner.needsCompact || owner.convState == nil || owner.deltaState == nil || owner.convState.DType() != inputType ||
			!slices.Equal(owner.convState.Dims(), []int{1, owner.convTail, owner.convDim}) {
			return nil
		}
		history[i] = owner.convState
		rowBatches[i] = b.Row(i)
	}

	output, next := apply(history)
	if output == nil || output.DType() != outputType || len(next) != rows ||
		!slices.Equal(output.Dims(), []int{rows, 1, view.rows[0].(*RecurrentCache).convDim}) {
		return nil
	}
	for i, state := range next {
		owner := view.rows[i].(*RecurrentCache)
		if state == nil || state == output || state.DType() != inputType ||
			!slices.Equal(state.Dims(), []int{1, owner.convTail, owner.convDim}) ||
			slices.Contains(history, state) || slices.Contains(next[:i], state) {
			return nil
		}
	}
	// Validate every result before advancing an owner. Q1 has no interior
	// split, but Put still captures a scheduled snapshot at its end offset.
	for i, row := range view.rows {
		owner := row.(*RecurrentCache)
		owner.Put(rowBatches[i], []*mlx.Array{next[i]}, []*mlx.Array{owner.deltaState})
	}
	return output
}
