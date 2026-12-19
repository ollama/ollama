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
	mask := nn.CausalMask()
	if keys := history.K().Dim(2); a.IndexWK != nil && keys > cfg.dsaTopK() {
		mask = nn.ArrayMask(a.selection(b, x, history.V(), keys, cfg))
	}
	values := history.WithValueWidth(int(cfg.HeadDim))
	return nn.ScaledDotProductAttention(b, q, scale, nn.WithKVHistory(values), nn.WithMask(mask))
}

// indexScoreBytes bounds the FP32 index scores ranked at once.
var indexScoreBytes = 64 << 20

// selection returns the additive [B, 1, L, K] mask that keeps, for each query,
// the causal keys among the indexer's top-k. The index score of key s for a
// query is sum_h w_h relu(q_h . k_s). Queries are ranked in blocks that bound
// the FP32 score tensor; the blocks stay in one graph, so the step pipelines.
func (a *sparseMQA) selection(b *batch.Batch, x, stored *mlx.Array, keys int, cfg *Config) *mlx.Array {
	Hi, Di := cfg.DSA.NumHeads, cfg.DSA.HeadDim
	B, L, K := int32(x.Dim(0)), int32(x.Dim(1)), int32(keys)

	qIn := a.IndexQNorm.Forward(x.AsType(mlx.DTypeFloat32)).AsType(x.DType())
	qi := mlx.Reshape(a.IndexWQ.Forward(qIn).AsType(mlx.DTypeFloat32), B, L, Hi, Di)
	w := mlx.MulScalar(a.IndexWeights.Forward(x).AsType(mlx.DTypeFloat32), float32(1/math.Sqrt(float64(Hi*Di))))

	// Index keys sit after the values in the stored rows.
	ki := mlx.SliceStartStop(stored, []int32{0, 0, 0, cfg.HeadDim}, []int32{B, 1, K, cfg.HeadDim + Di})
	ki = mlx.Transpose(mlx.Squeeze(ki, 1).AsType(mlx.DTypeFloat32), 0, 2, 1) // [B, Di, K]

	offsets := make([]int32, B)
	copy(offsets, b.SeqOffsets)
	rowOffsets := mlx.Reshape(mlx.NewArrayInt32(offsets, []int32{B}), B, 1, 1)
	keyPositions := mlx.Reshape(mlx.Arange(0, float64(K), 1, mlx.DTypeInt32), 1, 1, K)
	negInf := mlx.FromValue(float32(math.Inf(-1)))
	zero := mlx.FromValue(float32(0)).AsType(x.DType())

	chunk := max(1, indexScoreBytes/(4*int(B)*int(Hi)*int(K)))
	var parts []*mlx.Array
	for start := 0; start < int(L); start += chunk {
		end := min(start+chunk, int(L))
		n := int32(end - start)
		span := mlx.Slice(start, end)
		q := mlx.Reshape(qi.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()), B, n*Hi, Di)
		dots := mlx.Reshape(mlx.ReLU(mlx.Matmul(q, ki)), B, n, Hi, K)
		wc := mlx.ExpandDims(w.Slice(mlx.Slice(), span, mlx.Slice()), 2)
		scores := mlx.Squeeze(mlx.Matmul(wc, dots), 2) // [B, n, K]

		// Query i of row r sits at position offset_r + i; key s is causal when s <= that.
		pos := mlx.Add(rowOffsets, mlx.Reshape(mlx.Arange(float64(start), float64(end), 1, mlx.DTypeInt32), 1, n, 1))
		causal := keyPositions.LessEqual(pos)
		scores = mlx.Where(causal, scores, negInf)
		top := mlx.TopKIndices(scores, cfg.DSA.TopK)
		selected := mlx.Zeros(mlx.DTypeBool, int(B), int(n), int(K)).PutAlongAxis(top, mlx.BroadcastTo(mlx.FromValue(true), B, n, int32(cfg.DSA.TopK)), -1)
		keep := mlx.Where(causal, selected, mlx.FromValue(false))
		parts = append(parts, mlx.ExpandDims(mlx.Where(keep, zero, negInf.AsType(x.DType())), 1))
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return mlx.Concatenate(parts, 2)
}
