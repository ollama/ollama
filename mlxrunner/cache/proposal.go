package cache

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// BatchProposals joins equal-width draft blocks and pads only their incoming
// context features. Its layers strip the padding before writing each owner's
// context and block together, preserving rollback without copying wrapped windows.
// The returned lengths locate each block after its own real context.
// Layers borrow attention-cache owners, which must stay alive until the forward
// and its cache writes evaluate. Media and layout remain with their input row.
func BatchProposals(rows []*batch.Batch, caches [][]Cache) (*batch.Batch, []Layer, []int) {
	if len(rows) == 0 || len(rows) != len(caches) {
		panic("cache proposal batch: no rows or mismatched caches")
	}
	width := rows[0].InputIDs.Dim(1)
	contextLengths := make([]int, len(rows))
	ids := make([]*mlx.Array, len(rows))
	offsets, lengths := make([]int32, len(rows)), make([]int32, len(rows))
	var feature *mlx.Array
	maxContext := 0
	for i, row := range rows {
		if row.InputIDs.Dim(0) != 1 || row.InputIDs.Dim(1) != width || len(row.SeqOffsets) != 1 ||
			len(row.SeqQueryLens) != 1 || int(row.SeqQueryLens[0]) != width {
			panic("cache proposal batch: expected equal-width, unpadded proposal rows")
		}
		ids[i], offsets[i], lengths[i] = row.InputIDs, row.SeqOffsets[0], int32(width)
		if row.Hidden != nil {
			if row.Hidden.Dim(0) != 1 || (feature != nil && (row.Hidden.Dim(2) != feature.Dim(2) || row.Hidden.DType() != feature.DType())) {
				panic("cache proposal batch: incompatible proposal context features")
			}
			feature = row.Hidden
			contextLengths[i] = row.Hidden.Dim(1)
			maxContext = max(maxContext, contextLengths[i])
		}
	}
	layers, err := Batch(caches)
	if err != nil {
		panic(err)
	}
	for i, layer := range layers {
		view, ok := layer.(*attentionBatch)
		if !ok {
			// Batch keeps a singleton's original owner instead of wrapping it.
			if _, attention := layer.(Attention); len(rows) != 1 || !attention {
				panic("cache proposal batch: expected attention caches")
			}
			view = &attentionBatch{batchedLayer{rows: []Cache{caches[0][i]}}}
		}
		layers[i] = &proposalCache{attentionBatch: view, contextLengths: contextLengths, paddedContext: maxContext}
	}
	b := &batch.Batch{InputIDs: mlx.Concatenate(ids, 0), SeqOffsets: offsets, SeqQueryLens: lengths}
	for i, row := range rows {
		if len(row.Layout) > 0 {
			if b.Layout == nil {
				b.Layout = make([]any, len(rows))
			}
			b.Layout[i] = row.Layout[0]
		}
		for _, item := range row.Media {
			item.Seq = i
			b.Media = append(b.Media, item)
		}
	}
	if maxContext > 0 {
		features := make([]*mlx.Array, len(rows))
		for i, row := range rows {
			switch {
			case contextLengths[i] == 0:
				features[i] = mlx.Zeros(feature.DType(), 1, maxContext, feature.Dim(2))
			case contextLengths[i] < maxContext:
				features[i] = mlx.PadConstant(row.Hidden, []int{1}, []int{0}, []int{maxContext - contextLengths[i]})
			default:
				features[i] = row.Hidden
			}
		}
		b.Hidden = mlx.Concatenate(features, 0)
	}
	return b, layers, contextLengths
}

// proposalCache strips feature padding before the combined context/block
// write. Splitting that write would materialize wrapped rollback snapshots.
type proposalCache struct {
	*attentionBatch
	contextLengths []int
	paddedContext  int
}

func (c *proposalCache) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	c.check(b)
	n := c.paddedContext + b.InputIDs.Dim(1)
	if keys.Dim(0) != len(c.rows) || values.Dim(0) != len(c.rows) || keys.Dim(2) != n || values.Dim(2) != n {
		panic("cache proposal batch: key/value shape does not match context and proposal rows")
	}
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		k := keys.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		v := values.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice(), mlx.Slice())
		if n := c.contextLengths[i]; n < c.paddedContext {
			k = k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice()).Concatenate(2,
				k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.paddedContext, mlx.End), mlx.Slice()))
			v = v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, n), mlx.Slice()).Concatenate(2,
				v.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(c.paddedContext, mlx.End), mlx.Slice()))
		} else if row.Offset() == 0 {
			// An empty rotating cache can retain its first write directly.
			// Give it a compact row so it cannot retain its peers' storage.
			index := mlx.FromValues([]int32{0}, 1)
			k, v = k.TakeAxis(index, 0), v.TakeAxis(index, 0)
		}
		histories[i] = row.(Attention).Update(b.Row(i), k, v)
	}
	return nn.NewRowKVHistory(histories)
}
