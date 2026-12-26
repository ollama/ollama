package glm5

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type sparseAttention struct {
	QueryDown, QueryUp, KVDown, Out nn.LinearLayer
	QueryNorm, KVNorm               *nn.RMSNorm
	EmbedQuery, ExpandValues        *nn.MultiLinear
	RotaryFrequencies               *mlx.Array
	Indexer                         *sparseIndexer
}

type attentionSelection struct {
	mask, keyIndices *mlx.Array
}

func loadSparseAttention(w *weights, path string, cfg *textConfig, layer, poolSize int) *sparseAttention {
	eps := float32(1e-6)
	if poolSize > 1 {
		eps = cfg.Epsilon
	}
	a := &sparseAttention{
		QueryDown: w.linear(path + ".q_a_proj"), QueryUp: w.linear(path + ".q_b_proj"),
		KVDown: w.linear(path + ".kv_a_proj_with_mqa"), Out: w.linear(path + ".o_proj"),
		QueryNorm: w.norm(path+".q_a_layernorm", eps), KVNorm: w.norm(path+".kv_a_layernorm", eps),
	}
	p := w.linear(path + ".kv_b_proj")
	if w.err != nil {
		return a
	}
	var kvUp *mlx.Array
	switch p := p.(type) {
	case *nn.Linear:
		kvUp = p.Weight
	case *nn.QuantizedLinear:
		kvUp = mlx.Dequantize(p.Weight, p.Scales, p.QBiases, p.GroupSize, p.Bits, p.Mode, p.GlobalScale)
	}
	width := cfg.ContentWidth + cfg.ValueWidth
	if kvUp == nil || kvUp.NumDims() != 2 || kvUp.Dim(0) != cfg.Heads*width || kvUp.Dim(1) != cfg.KVRank {
		w.err = fmt.Errorf("invalid GLM latent expansion weights at %s.kv_b_proj", path)
		return a
	}
	kvUp = kvUp.Reshape(cfg.Heads, width, cfg.KVRank)
	a.EmbedQuery = nn.NewMultiLinear(kvUp.Slice(mlx.Slice(), mlx.Slice(0, cfg.ContentWidth), mlx.Slice()).Transpose(0, 2, 1))
	a.ExpandValues = nn.NewMultiLinear(kvUp.Slice(mlx.Slice(), mlx.Slice(cfg.ContentWidth, width), mlx.Slice()))
	if cfg.RotaryWidth != 0 && (cfg.RotaryInterleave || cfg.IndexerInterleave) {
		a.RotaryFrequencies = glmRotaryFrequencies(cfg.RotaryWidth, cfg.Rope.Theta)
	}
	if cfg.IndexLayers[layer] == "full" {
		path += ".indexer"
		a.Indexer = &sparseIndexer{
			Query: w.linear(path + ".wq_b"), Key: w.linear(path + ".wk"), Mix: w.linear(path + ".weights_proj"),
			KeyNorm:           &nn.LayerNorm{Weight: w.tensor(path + ".k_norm.weight"), Bias: w.tensor(path + ".k_norm.bias"), Eps: 1e-6},
			RotaryFrequencies: a.RotaryFrequencies,
			pool:              poolSize,
		}
		if poolSize > 1 {
			a.Indexer.PoolGate = w.tensor(path + ".index_kpool_compress_gate")
			a.Indexer.PoolPosition = w.tensor(path + ".index_kpool_compress_ape")
		}
	}
	return a
}

func (a *sparseAttention) forward(x *mlx.Array, b *batch.Batch, cached cache.Attention, offsets *mlx.Array, cfg *textConfig, selection []attentionSelection) (*mlx.Array, []attentionSelection) {
	rows, length := x.Dim(0), x.Dim(1)
	width := cfg.ContentWidth + cfg.RotaryWidth
	compressedQ := a.QueryNorm.Forward(a.QueryDown.Forward(x), 0)
	q := a.QueryUp.Forward(compressedQ).Reshape(rows, length, cfg.Heads, width).Transpose(0, 2, 1, 3)
	k := mlx.ExpandDims(a.KVDown.Forward(x), 1)
	queries := a.EmbedQuery.Forward(q.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, cfg.ContentWidth)))
	keys := a.KVNorm.Forward(k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, cfg.KVRank)), 0)
	if cfg.RotaryWidth != 0 {
		qPos := q.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(cfg.ContentWidth, width))
		kPos := k.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(cfg.KVRank, cfg.KVRank+cfg.RotaryWidth))
		qPos = rotateGLM(qPos, offsets, a.RotaryFrequencies, cfg.RotaryWidth, cfg.RotaryInterleave, cfg.Rope.Theta)
		kPos = rotateGLM(kPos, offsets, a.RotaryFrequencies, cfg.RotaryWidth, cfg.RotaryInterleave, cfg.Rope.Theta)
		queries = mlx.Concatenate([]*mlx.Array{queries, qPos}, -1)
		keys = mlx.Concatenate([]*mlx.Array{keys, kPos}, -1)
	}
	// Keep one latent per token. Only full-indexer layers use the cache's
	// second slot, for the lightweight index keys. Their selections are
	// reused by subsequent shared-indexer layers for this forward pass.
	var indexKeys *mlx.Array
	if a.Indexer != nil {
		indexKeys = mlx.ExpandDims(a.Indexer.normalizeKey(a.Indexer.Key.Forward(x)), 1)
		indexKeys = a.Indexer.rotate(indexKeys, offsets, cfg)
		if a.Indexer.PoolGate != nil {
			gate := x.Matmul(a.Indexer.PoolGate.AsType(x.DType()).Transpose(1, 0))
			indexKeys = mlx.Concatenate([]*mlx.Array{indexKeys, mlx.ExpandDims(gate, 1)}, -1)
		}
		selection = make([]attentionSelection, rows)
	}
	var histories []*nn.KVHistory
	if cached != nil {
		if indexKeys == nil {
			// The disk checkpoint requires nonempty tensors in both KV slots.
			indexKeys = mlx.Zeros(keys.DType(), rows, 1, length, 1)
		}
		history := cached.Update(b, keys, indexKeys)
		histories = history.Rows()
		if histories == nil {
			histories = []*nn.KVHistory{history}
		}
	}

	var output []*mlx.Array
	for row := range rows {
		rangeRow := mlx.Slice(row, row+1)
		valid := int(b.SeqQueryLens[row])
		span := mlx.Slice(0, valid)
		qRow := queries.Slice(rangeRow, mlx.Slice(), span, mlx.Slice())
		var kRow *mlx.Array
		if cached != nil {
			kRow = histories[row].K()
		} else {
			kRow = keys.Slice(rangeRow, mlx.Slice(), span, mlx.Slice())
		}
		if a.Indexer != nil && kRow.Dim(2) > cfg.IndexTopK {
			var iRow *mlx.Array
			if cached != nil {
				iRow = histories[row].V()
			} else {
				iRow = indexKeys.Slice(rangeRow, mlx.Slice(), span, mlx.Slice())
			}
			xRow := x.Slice(rangeRow, span, mlx.Slice())
			cq := compressedQ.Slice(rangeRow, span, mlx.Slice())
			pos := offsets.Slice(rangeRow)
			// With one query and a long history, gathering the selected keys
			// keeps attention work proportional to the model's index budget.
			gather := valid == 1 && kRow.Dim(2) >= 4*cfg.IndexTopK && mlx.MetalIsAvailable()
			selection[row] = a.Indexer.selectKeys(xRow, cq, iRow, pos, cfg, gather)
		}
		mask := nn.CausalMask()
		if len(selection) > 0 {
			picked := selection[row]
			if picked.keyIndices != nil {
				kRow = mlx.Take(kRow, picked.keyIndices, 2)
				mask = nn.AttentionMask{}
			} else if picked.mask != nil {
				mask = nn.ArrayMask(picked.mask)
			}
		}
		values := kRow.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, cfg.KVRank))
		rowBatch := b.Row(row)
		if valid < length {
			// SDPA derives its mask width from InputIDs. Use the same
			// unpadded span as qRow and pad the result afterward.
			rowBatch = &batch.Batch{
				InputIDs:     rowBatch.InputIDs.Slice(mlx.Slice(), span),
				SeqOffsets:   rowBatch.SeqOffsets,
				SeqQueryLens: rowBatch.SeqQueryLens,
			}
		}
		y := nn.ScaledDotProductAttention(rowBatch, qRow, attentionScale(width), nn.WithKVHistory(nn.NewKVHistory(kRow, values, nil)), nn.WithMask(mask))
		if valid < length {
			y = mlx.Pad(y, []int{2}, []int{0}, []int{length - valid}, mlx.FromValue(float32(0)), "constant")
		}
		output = append(output, y)
	}
	out := output[0]
	if len(output) > 1 {
		out = mlx.Concatenate(output, 0)
	}
	out = a.ExpandValues.Forward(out).Transpose(0, 2, 1, 3).Reshape(rows, length, cfg.Heads*cfg.ValueWidth)
	return a.Out.Forward(out), selection
}

type sparseIndexer struct {
	Query, Key, Mix        nn.LinearLayer
	KeyNorm                *nn.LayerNorm
	PoolGate, PoolPosition *mlx.Array
	RotaryFrequencies      *mlx.Array
	pool                   int
}

func (s *sparseIndexer) normalizeKey(key *mlx.Array) *mlx.Array {
	// Both indexers apply the affine in FP32 before rounding the BF16 key.
	norm := s.KeyNorm
	return mlx.LayerNormFn(key.AsType(mlx.DTypeFloat32), norm.Weight.AsType(mlx.DTypeFloat32),
		norm.Bias.AsType(mlx.DTypeFloat32), norm.Eps).AsType(key.DType())
}

func (s *sparseIndexer) poolKeys(keys, gates *mlx.Array) *mlx.Array {
	logits := gates.AsType(mlx.DTypeFloat32).Add(s.PoolPosition.AsType(mlx.DTypeFloat32))
	weights := mlx.SoftmaxAxis(logits, 2, true).AsType(keys.DType())
	// Round each product to the key dtype, then accumulate the pool in FP32.
	products := mlx.Mul(weights, keys)
	return products.AsType(mlx.DTypeFloat32).SumAxis(2, false).AsType(keys.DType())
}

func (s *sparseIndexer) rotate(x, offsets *mlx.Array, cfg *textConfig) *mlx.Array {
	if cfg.RotaryWidth == 0 {
		return x
	}
	return rotateGLM(x, offsets, s.RotaryFrequencies, cfg.RotaryWidth, cfg.IndexerInterleave, cfg.Rope.Theta)
}

func glmRotaryFrequencies(width int, theta float32) *mlx.Array {
	frequencies := make([]float32, width/2)
	for i := range frequencies {
		// The publisher rounds the positive power to FP32 before taking
		// its reciprocal. Evaluating the equivalent negative power can
		// cross a BF16 rounding boundary later in the positional phase.
		exponent := float32(2*i) / float32(width)
		power := float32(math.Pow(float64(theta), float64(exponent)))
		frequencies[i] = 1 / power
	}
	return mlx.FromValues(frequencies, 1, 1, 1, len(frequencies))
}

func rotateGLM(x, offsets, frequencies *mlx.Array, width int, interleaved bool, theta float32) *mlx.Array {
	if !interleaved {
		return mlx.RoPEWithBase(x, width, false, theta, 1, offsets)
	}
	rows, heads, length, channels := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	positions := mlx.Arange(0, float64(length), 1, mlx.DTypeFloat32).Reshape(1, 1, length, 1)
	positions = positions.Add(offsets.AsType(mlx.DTypeFloat32).Reshape(rows, 1, 1, 1))
	angles := positions.Multiply(frequencies)
	// Interleaved GLM rounds the trigonometric values and each product to the
	// projection dtype before adding or subtracting the rotated components.
	cos, sin := mlx.Cos(angles).AsType(x.DType()), mlx.Sin(angles).AsType(x.DType())
	even := x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, width, 2))
	odd := x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(1, width, 2))
	y := mlx.Stack([]*mlx.Array{
		even.Multiply(cos).Subtract(odd.Multiply(sin)),
		odd.Multiply(cos).Add(even.Multiply(sin)),
	}, -1).Reshape(rows, heads, length, width)
	if width < channels {
		y = mlx.Concatenate([]*mlx.Array{y, x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(width, channels))}, -1)
	}
	return y
}

// selectKeys ranks causal keys in blocks of queries to bound the FP32 score
// tensor. A single decode query can gather its keys instead of making a mask.
func (s *sparseIndexer) selectKeys(x, compressedQ, keys, offsets *mlx.Array, cfg *textConfig, gather bool) attentionSelection {
	length, count := x.Dim(1), keys.Dim(2)
	candidates := count / s.pool
	budget := cfg.IndexTopK / s.pool
	// All completed pools fit, and the unfinished tail is always visible.
	if candidates <= budget {
		return attentionSelection{}
	}
	if s.pool > 1 {
		packed := keys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, candidates*s.pool), mlx.Slice())
		packed = packed.Reshape(1, candidates, s.pool, 2*cfg.IndexWidth)
		key := packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, cfg.IndexWidth))
		gate := packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(cfg.IndexWidth, 2*cfg.IndexWidth))
		keys = s.poolKeys(key, gate).Reshape(1, 1, candidates, cfg.IndexWidth)
	}
	q := s.Query.Forward(compressedQ).Reshape(1, length, cfg.IndexHeads, cfg.IndexWidth).Transpose(0, 2, 1, 3)
	q = s.rotate(q, offsets, cfg).AsType(mlx.DTypeFloat32)
	k := keys.AsType(mlx.DTypeFloat32).Transpose(0, 1, 3, 2)
	mix := mlx.MulScalar(s.Mix.Forward(x).AsType(mlx.DTypeFloat32), attentionScale(cfg.IndexHeads))
	keyPositions := mlx.Arange(0, float64(count), 1, mlx.DTypeInt32).Reshape(1, 1, count)
	const indexScoreBytes = 64 << 20
	poolEnds := mlx.Arange(float64(s.pool-1), float64(candidates*s.pool), float64(s.pool), mlx.DTypeInt32).Reshape(1, 1, candidates)
	chunk := max(1, indexScoreBytes/(4*cfg.IndexHeads*candidates))
	var parts []*mlx.Array
	for start := 0; start < length; start += chunk {
		end := min(start+chunk, length)
		span := mlx.Slice(start, end)
		scores := q.Slice(mlx.Slice(), mlx.Slice(), span, mlx.Slice()).Matmul(k)
		scores = mlx.Maximum(mlx.MulScalar(scores, attentionScale(cfg.IndexWidth)), mlx.FromValue(float32(0)))
		weights := mix.Slice(mlx.Slice(), span, mlx.Slice()).Transpose(0, 2, 1)
		scores = mlx.Mul(scores, mlx.ExpandDims(weights, -1)).SumAxis(1, false)
		queryPositions := mlx.Arange(float64(count-length+start), float64(count-length+end), 1, mlx.DTypeInt32).Reshape(1, end-start, 1)
		scores = mlx.Where(poolEnds.LessEqual(queryPositions), scores, mlx.FromValue(float32(math.Inf(-1))))
		selected := mlx.Argpartition(mlx.Neg(scores), budget-1, -1).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, budget)).AsType(mlx.DTypeInt32)
		if gather {
			selected = mlx.TakeAlongAxis(selected, mlx.Argsort(selected, -1), -1)
		}
		if s.pool > 1 {
			withinPool := mlx.Arange(0, float64(s.pool), 1, mlx.DTypeInt32)
			selected = mlx.MulScalar(mlx.ExpandDims(selected, -1), float32(s.pool)).Add(withinPool)
			selected = selected.Reshape(1, end-start, cfg.IndexTopK)
		}
		if gather {
			indices := mlx.Flatten(selected)
			if tail := candidates * s.pool; tail < count {
				indices = mlx.Concatenate([]*mlx.Array{indices, mlx.Arange(float64(tail), float64(count), 1, mlx.DTypeInt32)}, 0)
			}
			return attentionSelection{keyIndices: indices}
		}
		causal := keyPositions.LessEqual(queryPositions)
		visible := mlx.Zeros(mlx.DTypeBool, 1, end-start, count).PutAlongAxis(selected, mlx.BroadcastTo(mlx.FromValue(true), 1, int32(end-start), int32(cfg.IndexTopK)), -1)
		if s.pool > 1 {
			visibleEnd := mlx.AddScalar(queryPositions, 1)
			tailStart := mlx.MulScalar(mlx.FloorDivideScalar(visibleEnd, int32(s.pool)), float32(s.pool))
			// Clear selections from incomplete pools before admitting their visible tail.
			visible = mlx.Where(keyPositions.Less(tailStart), visible, causal)
		}
		visible = mlx.Where(causal, visible, mlx.FromValue(false))
		part := mlx.ExpandDims(mlx.Where(visible, mlx.FromValue(float32(0)), mlx.FromValue(float32(math.Inf(-1)))), 1)
		mlx.Eval(part)
		parts = append(parts, part)
	}
	if len(parts) == 1 {
		return attentionSelection{mask: parts[0]}
	}
	return attentionSelection{mask: mlx.Concatenate(parts, 2)}
}
