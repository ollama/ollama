package nemochonk

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// sparseMQA is NoPE multi-query attention with a DeepSeek-style lightning
// indexer: past the indexer's top-k, each query attends only to the keys the
// indexer ranks highest. Within the top-k it is plain causal attention.
//
// The cache stores the indexer key after each token's value, so one KV cache
// keeps the attention and indexer histories aligned.
type sparseMQA struct {
	WQ, WK, WV, WO nn.LinearLayer

	IndexQNorm   *nn.LayerNorm
	IndexWQ      nn.LinearLayer
	IndexWK      nn.LinearLayer
	IndexKNorm   *nn.LayerNorm
	IndexWeights nn.LinearLayer
}

func (a *sparseMQA) Forward(b *batch.Batch, x *mlx.Array, c cache.Layer, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	H, D := cfg.NumHeads, cfg.HeadDim

	q := mlx.Transpose(mlx.Reshape(a.WQ.Forward(x), B, L, H, D), 0, 2, 1, 3)
	k := mlx.Transpose(mlx.Reshape(a.WK.Forward(x), B, L, 1, D), 0, 2, 1, 3)
	v := mlx.Transpose(mlx.Reshape(a.WV.Forward(x), B, L, 1, D), 0, 2, 1, 3)
	scale := float32(1 / math.Sqrt(float64(D)))

	stored := v
	if a.IndexWK != nil {
		indexKey := a.IndexKNorm.Forward(a.IndexWK.Forward(x).AsType(mlx.DTypeFloat32)).AsType(x.DType())
		stored = mlx.Concatenate([]*mlx.Array{v, mlx.ExpandDims(indexKey, 1)}, -1)
	}

	var history *nn.KVHistory
	if c != nil {
		history = c.(cache.Attention).Update(b, k, stored)
	} else {
		history = nn.NewKVHistory(k, stored, nil)
	}
	out := a.attend(b, q, x, history, scale, cfg)
	return a.WO.Forward(mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, H*D))
}

// attend runs the sparse attention of queries q [B, H, L, D] over history,
// one request at a time when the cache keeps independent rows.
func (a *sparseMQA) attend(b *batch.Batch, q, x *mlx.Array, history *nn.KVHistory, scale float32, cfg *Config) *mlx.Array {
	if rows := history.Rows(); rows != nil {
		outs := make([]*mlx.Array, len(rows))
		for i, row := range rows {
			outs[i] = a.attend(b.Row(i), b.RowSlice(q, i, 2), b.RowSlice(x, i, 1), row, scale, cfg)
		}
		return mlx.Concatenate(outs, b.RowConcatenateAxis(2))
	}
	values := history.WithValueWidth(int(cfg.HeadDim))
	keys := history.K().Dim(2)
	if a.IndexWK == nil || keys <= cfg.dsaTopK() {
		return nn.ScaledDotProductAttention(b, q, scale, nn.WithKVHistory(values), nn.WithMask(nn.CausalMask()))
	}
	// Past the top-k each query attends only its selected keys. The indexed
	// kernel reads them from the history in place, so no [L, K] mask or score
	// tensor exists on any backend.
	selected, queryEnds := a.selection(b, x, a.indexKeys(history.V(), keys, cfg), cfg)
	out := mlx.IndexedBlockScaledDotProductAttention(q, history.K(), values.V(), selected, queryEnds, 1, scale)
	// Padded queries output zero, as from nn.ScaledDotProductAttention.
	if padding := nn.QPaddingMask(b, mlx.DTypeFloat32); !padding.IsZero() {
		valid := padding.AsArray(b, 1, mlx.DTypeFloat32).Equal(mlx.FromValue(float32(0)))
		out = mlx.Where(valid, out, mlx.FromValue(float32(0)).AsType(out.DType()))
	}
	return out
}

// indexScoreBytes bounds the FP32 index scores ranked at once.
var indexScoreBytes = 64 << 20

// indexKeys returns the FP32 index keys [B, Di, K], which sit after the values
// in the stored rows.
func (a *sparseMQA) indexKeys(stored *mlx.Array, keys int, cfg *Config) *mlx.Array {
	B, Di := int32(stored.Dim(0)), cfg.DSA.HeadDim
	ki := mlx.SliceStartStop(stored, []int32{0, 0, 0, cfg.HeadDim}, []int32{B, 1, int32(keys), cfg.HeadDim + Di})
	return mlx.Transpose(mlx.Squeeze(ki, 1).AsType(mlx.DTypeFloat32), 0, 2, 1)
}

// selection returns, for each query, the positions of the indexer's top-k keys
// [B, L, TopK] and the query's causal end [B, L], past which the attention
// ignores a selected position. The index score of key s for a query is
// sum_h w_h relu(q_h . k_s). Queries are ranked in blocks that bound the FP32
// score tensor; the blocks stay in one graph, so the step pipelines. ki holds
// the index keys from indexKeys.
func (a *sparseMQA) selection(b *batch.Batch, x, ki *mlx.Array, cfg *Config) (selected, queryEnds *mlx.Array) {
	Hi, Di := cfg.DSA.NumHeads, cfg.DSA.HeadDim
	B, L, K := int32(x.Dim(0)), int32(x.Dim(1)), int32(ki.Dim(2))

	qIn := a.IndexQNorm.Forward(x.AsType(mlx.DTypeFloat32)).AsType(x.DType())
	qi := mlx.Reshape(a.IndexWQ.Forward(qIn).AsType(mlx.DTypeFloat32), B, L, Hi, Di)
	w := mlx.MulScalar(a.IndexWeights.Forward(x).AsType(mlx.DTypeFloat32), float32(1/math.Sqrt(float64(Hi*Di))))

	offsets := make([]int32, B)
	copy(offsets, b.SeqOffsets)
	rowOffsets := mlx.Reshape(mlx.NewArrayInt32(offsets, []int32{B}), B, 1, 1)
	keyPositions := mlx.Reshape(mlx.Arange(0, float64(K), 1, mlx.DTypeInt32), 1, 1, K)
	negInf := mlx.FromValue(float32(math.Inf(-1)))
	// Query i of row r sits at position offset_r + i; key s is causal when s <= that.
	positions := mlx.Add(rowOffsets, mlx.Reshape(mlx.Arange(0, float64(L), 1, mlx.DTypeInt32), 1, L, 1))

	chunk := max(1, indexScoreBytes/(4*int(B)*int(Hi)*int(K)))
	var parts []*mlx.Array
	for start := 0; start < int(L); start += chunk {
		end := min(start+chunk, int(L))
		// Only the block's top-k indices leave its scope, so the block's
		// scores are not also held by the Go side until the step ends.
		parts = append(parts, mlx.ScopedArrays(func() []*mlx.Array {
			n := int32(end - start)
			span := mlx.Slice(start, end)
			q := mlx.Reshape(qi.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()), B, n*Hi, Di)
			dots := mlx.Reshape(mlx.ReLU(mlx.Matmul(q, ki)), B, n, Hi, K)
			wc := mlx.ExpandDims(w.Slice(mlx.Slice(), span, mlx.Slice()), 2)
			scores := mlx.Squeeze(mlx.Matmul(wc, dots), 2) // [B, n, K]

			// A query with fewer causal keys than the top-k also selects
			// later keys; its causal end drops them.
			pos := positions.Slice(mlx.Slice(), span, mlx.Slice())
			scores = mlx.Where(keyPositions.LessEqual(pos), scores, negInf)
			return []*mlx.Array{mlx.TopKIndices(scores, cfg.DSA.TopK)}
		})[0])
	}
	selected = parts[0]
	if len(parts) > 1 {
		selected = mlx.Concatenate(parts, 1)
	}
	return selected.AsType(mlx.DTypeInt32), mlx.Squeeze(mlx.AddScalar(positions, 1), 2).AsType(mlx.DTypeInt32)
}
