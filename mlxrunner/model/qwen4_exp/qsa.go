package qwen4_exp

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type fullAttention struct {
	QProj nn.LinearLayer
	KProj nn.LinearLayer
	VProj nn.LinearLayer
	OProj nn.LinearLayer
	QNorm *nn.RMSNorm
	KNorm *nn.RMSNorm

	Indexer *attentionIndexer
}

type attentionIndexer struct {
	QKProj nn.LinearLayer
	QNorm  *nn.RMSNorm
	KNorm  *nn.RMSNorm
}

func loadFullAttention(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string, eps float32) (*fullAttention, error) {
	a := &fullAttention{
		QProj: linears.Make(prefix + ".q_proj"),
		KProj: linears.Make(prefix + ".k_proj"),
		VProj: linears.Make(prefix + ".v_proj"),
		OProj: linears.Make(prefix + ".o_proj"),
	}
	var err error
	if a.QProj == nil || a.KProj == nil || a.VProj == nil || a.OProj == nil {
		return nil, fmt.Errorf("missing attention projection at %s", prefix)
	}
	if a.QNorm, err = loadNorm(tensors, prefix+".q_norm", eps); err != nil {
		return nil, err
	}
	if a.KNorm, err = loadNorm(tensors, prefix+".k_norm", eps); err != nil {
		return nil, err
	}

	idx := &attentionIndexer{}
	if idx.QKProj, err = requiredLinear(linears, prefix+".indexer.index_qk_proj"); err != nil {
		return nil, err
	}
	if idx.QNorm, err = loadNorm(tensors, prefix+".indexer.q_layernorm", eps); err != nil {
		return nil, err
	}
	if idx.KNorm, err = loadNorm(tensors, prefix+".indexer.k_layernorm", eps); err != nil {
		return nil, err
	}
	a.Indexer = idx
	return a, nil
}

// project computes one forward's query/gate, key, value and indexer
// projections, which all read x: one rows launch when every weight is MXFP8
// or unquantized BF16, per weight through mxfp8Project otherwise.
func (a *fullAttention) project(x *mlx.Array) (qg, k, v, index *mlx.Array) {
	slots := [4]*mxfp8RowsSlot{
		rowsSlot(a.QProj, 0, 0),
		rowsSlot(a.KProj, 1, 0),
		rowsSlot(a.VProj, 2, 0),
		rowsSlot(a.Indexer.QKProj, 3, 0),
	}
	if outs := projectMulti(x, slots); outs != nil {
		return outs[0], outs[1], outs[2], outs[3]
	}
	return mxfp8Project(a.QProj, x), mxfp8Project(a.KProj, x), mxfp8Project(a.VProj, x), mxfp8Project(a.Indexer.QKProj, x)
}

func (a *fullAttention) Forward(x *mlx.Array, b *batch.Batch, c, side cache.Layer, rope ropeTables, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])

	qgFlat, kFlat, vFlat, indexFlat := a.project(x)
	qg := mlx.Reshape(qgFlat, B, L, cfg.NumAttentionHeads, cfg.HeadDim*2)
	gate := qg.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(int(cfg.HeadDim), mlx.End))
	gate = mlx.Reshape(gate, B, L, cfg.NumAttentionHeads*cfg.HeadDim)

	var q, k, v, indexQ, rawIndexK *mlx.Array
	if p, ok := qsaPrep(qgFlat, kFlat, vFlat, indexFlat, rope.cos, rope.sin, a.QNorm.Weight, a.KNorm.Weight, a.Indexer.QNorm.Weight, cfg); ok {
		q, k, v, indexQ, rawIndexK = p.q, p.k, p.v, p.indexQ, p.indexK
	} else {
		q, k, v = a.prepareGraph(qg, kFlat, vFlat, rope, cfg)
		indexQ, rawIndexK = a.Indexer.prepareGraph(indexFlat, rope.cos, rope.sin, cfg)
	}

	var mainHistory, indexHistory *nn.KVHistory
	if c != nil {
		mainHistory = c.(cache.Attention).Update(b, k, v)
		if side == nil {
			panic("QSA side cache is missing")
		}
		indexHistory = side.(cache.Attention).Update(b, rawIndexK, rope.positions)
	}

	var out *mlx.Array
	if mainHistory == nil {
		out = nn.ScaledDotProductAttention(b, q, cfg.Scale,
			nn.WithKV(k, v, b.SeqQueryLens), nn.WithMask(nn.CausalMask()))
	} else {
		out = a.attend(b, q, indexQ, mainHistory, indexHistory, cfg)
	}
	if gated := qsaGate(out, qgFlat); gated != nil {
		return mxfp8Project(a.OProj, gated)
	}
	out = mlx.Reshape(mlx.Transpose(out, 0, 2, 1, 3), B, L, cfg.NumAttentionHeads*cfg.HeadDim)
	out = mlx.Mul(out, mlx.Sigmoid(gate))
	return mxfp8Project(a.OProj, out)
}

// attend uses each request's own sparse-selection budget and history length.
// The projections remain batched; attention does not pad or copy KV histories.
// A packed batch slices each request's query segment and joins the outputs
// along the query axis.
func (a *fullAttention) attend(b *batch.Batch, q, indexQ *mlx.Array, main, index *nn.KVHistory, cfg *Config) *mlx.Array {
	if rows := main.Rows(); rows != nil {
		outputs := make([]*mlx.Array, len(rows))
		for i, row := range rows {
			outputs[i] = a.attend(b.Row(i),
				b.RowSlice(q, i, 2),
				b.RowSlice(indexQ, i, 2),
				row, index.Rows()[i], cfg)
		}
		return mlx.Concatenate(outputs, b.RowConcatenateAxis(2))
	}
	keyLength := int32(q.Dim(2))
	for _, offset := range b.SeqOffsets {
		keyLength = max(keyLength, offset+int32(q.Dim(2)))
	}
	if keyLength <= cfg.IndexerBudget {
		return nn.ScaledDotProductAttention(b, q, cfg.Scale, nn.WithKVHistory(main), nn.WithMask(nn.CausalMask()))
	}
	// The indexer cache hands over compressed keys it already built, so a step
	// only pays for the blocks its own tokens completed. The selection reads
	// the raw four-head scores; its reduction belongs to the path that needs
	// it.
	compressed := index.K()
	scores := mlx.Matmul(indexQ.AsType(mlx.DTypeFloat32), mlx.Transpose(compressed.AsType(mlx.DTypeFloat32), 0, 1, 3, 2))
	blocks, queryEnds := qsaLogicalBlocks(scores, b, keyLength, cfg)
	return qsaSparseAttention(q, main, blocks, queryEnds, int(keyLength), cfg)
}

// prepareGraph is qsaPrep's graph path for q, k and v, and its reference.
func (a *fullAttention) prepareGraph(qg, kFlat, vFlat *mlx.Array, rope ropeTables, cfg *Config) (q, k, v *mlx.Array) {
	B, L := int32(qg.Dim(0)), int32(qg.Dim(1))
	q = qg.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(cfg.HeadDim)))
	k = mlx.Reshape(kFlat, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	v = mlx.Reshape(vFlat, B, L, cfg.NumKeyValueHeads, cfg.HeadDim)
	q = a.QNorm.Forward(q, cfg.RMSNormEps)
	k = a.KNorm.Forward(k, cfg.RMSNormEps)
	q = mlx.Transpose(q, 0, 2, 1, 3)
	k = mlx.Transpose(k, 0, 2, 1, 3)
	v = mlx.Transpose(v, 0, 2, 1, 3)
	q = applyQwenRoPE(q, rope.cos, rope.sin, cfg.RopeDim)
	k = applyQwenRoPE(k, rope.cos, rope.sin, cfg.RopeDim)
	return q, k, v
}

// prepareGraph is qsaPrep's graph path for the indexer query and raw key.
func (a *attentionIndexer) prepareGraph(projected, cos, sin *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	B, L := int32(projected.Dim(0)), int32(projected.Dim(1))
	split := int(cfg.IndexerNumHeads * cfg.IndexerHeadDim)
	q := projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, split))
	k := projected.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(split, int((cfg.IndexerNumHeads+cfg.IndexerKVHeads)*cfg.IndexerHeadDim)))
	q = mlx.Reshape(q, B, L, cfg.IndexerNumHeads, cfg.IndexerHeadDim)
	q = a.QNorm.Forward(q, cfg.RMSNormEps)
	q = applyQwenRoPE(mlx.Transpose(q, 0, 2, 1, 3), cos, sin, cfg.RopeDim)
	// Keys must stay raw in the cache: compression averages in FP32 before
	// normalization and applies RoPE at each complete block's first position.
	k = mlx.Transpose(mlx.Reshape(k, B, L, cfg.IndexerKVHeads, cfg.IndexerHeadDim), 0, 2, 1, 3)
	return q, k
}

// canonicalRopePositionRows returns exact position rows for every token of
// the forward: [B, 1, L, 3] rectangularly, or [1, 1, L, 3] for a packed
// batch, whose L covers several requests' segments. MRoPE input is the
// channel-major [B][3][L] layout used by the vision path, which is
// rectangular-only.
func canonicalRopePositionRows(b *batch.Batch, L int32, mrope []int32) *mlx.Array {
	B := len(b.SeqOffsets)
	size := B * int(L) * 3
	if b.Packed() {
		size = int(L) * 3
	}
	rows := make([]int32, size)
	for r, base := range b.SeqOffsets {
		start, count := r*int(L), int(L)
		if b.Packed() {
			start, count = b.RowExtent(r)
		}
		for i := range count {
			row := (start + i) * 3
			if mrope == nil {
				p := base + int32(i)
				rows[row], rows[row+1], rows[row+2] = p, p, p
				continue
			}
			channel := mrope[r*3*int(L):]
			rows[row] = channel[i]
			rows[row+1] = channel[int(L)+i]
			rows[row+2] = channel[2*int(L)+i]
		}
	}
	if b.Packed() {
		return mlx.FromValues(rows, 1, 1, int(L), 3)
	}
	return mlx.FromValues(rows, B, 1, int(L), 3)
}

// ropeTables holds one forward's rotary positions and the table pair built
// from them. Positions are per request, not per layer, so every attention
// layer in a forward shares the same tables.
type ropeTables struct {
	positions *mlx.Array
	cos, sin  *mlx.Array
}

func newRopeTables(cfg *Config, positions *mlx.Array, dtype mlx.DType) ropeTables {
	cos, sin := qsaRopeCosSin(cfg, positions, dtype)
	return ropeTables{positions: positions, cos: cos, sin: sin}
}

// qsaRopeCosSin builds the main attention's exact 1D/MRoPE tables from
// arbitrary cached positions. positions is [B, 1, L, 3]. The tables are
// computed in float32 and rounded to dtype here because every consumer
// applies them to a dtype activation.
func qsaRopeCosSin(cfg *Config, positions *mlx.Array, dtype mlx.DType) (cos, sin *mlx.Array) {
	half := int(cfg.RopeDim) / 2
	selector := make([]int32, half)
	sections := cfg.RopeParameters.MRoPESection
	if len(sections) == 3 && cfg.RopeParameters.MRoPEInterleaved {
		for channel := int32(1); channel <= 2; channel++ {
			limit := min(int(sections[channel])*3, half)
			for i := int(channel); i < limit; i += 3 {
				selector[i] = channel
			}
		}
	}

	invFreq := make([]float32, half)
	for i := range invFreq {
		invFreq[i] = float32(1 / math.Pow(float64(cfg.RopeParameters.RopeTheta), float64(2*i)/float64(cfg.RopeDim)))
	}
	selected := mlx.Take(positions, mlx.FromValues(selector, half), 3).AsType(mlx.DTypeFloat32)
	angles := mlx.Mul(selected, mlx.FromValues(invFreq, 1, 1, 1, half))
	// The rotated layout duplicates the half table, which a last-axis tile
	// produces as one copy instead of the two a two-input concatenate costs.
	embedding := mlx.Tile(angles, []int32{1, 1, 1, 2})
	return mlx.Cos(embedding).AsType(dtype), mlx.Sin(embedding).AsType(dtype)
}

func applyQwenRoPE(x, cos, sin *mlx.Array, ropeDim int32) *mlx.Array {
	headDim := int32(x.Dim(3))
	rot := x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(ropeDim)))
	half := int(ropeDim / 2)
	left := rot.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, half))
	right := rot.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(half, mlx.End))
	rotated := mlx.Concatenate([]*mlx.Array{mlx.Neg(right), left}, -1)
	// The tables arrive in the activation dtype, so this cast is a no-op on
	// the model path and only bites for a caller that built float32 tables.
	out := mlx.Add(
		mlx.Mul(rot, cos.AsType(x.DType())),
		mlx.Mul(rotated, sin.AsType(x.DType())),
	)
	if ropeDim == headDim {
		return out
	}
	pass := x.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(int(ropeDim), mlx.End))
	return mlx.Concatenate([]*mlx.Array{out, pass}, -1)
}

func qsaCompressedKeys(rawKeys, positions *mlx.Array, indexer *attentionIndexer, cfg *Config) *mlx.Array {
	ratio := cfg.IndexerCompressRatio
	groups := int32(rawKeys.Dim(2)) / ratio
	complete := groups * ratio
	rawKeys = rawKeys.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(complete)), mlx.Slice())
	rawKeys = mlx.Reshape(rawKeys, int32(rawKeys.Dim(0)), int32(rawKeys.Dim(1)), groups, ratio, cfg.IndexerHeadDim)
	pooled := mlx.Mean(rawKeys.AsType(mlx.DTypeFloat32), 3, false).AsType(rawKeys.DType())
	pooled = indexer.KNorm.Forward(pooled, cfg.RMSNormEps)

	positions = positions.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(complete)), mlx.Slice())
	positions = mlx.Reshape(positions, int32(positions.Dim(0)), int32(positions.Dim(1)), groups, ratio, 3)
	positions = mlx.Squeeze(positions.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0), mlx.Slice()), 3)
	cos, sin := qsaRopeCosSin(cfg, positions, pooled.DType())
	return applyQwenRoPE(pooled, cos, sin, cfg.RopeDim)
}

// qsaBlockFrame holds what the compressed-block top-k derives from the batch
// and the history length alone. Every attention layer of a forward selects
// from the same frame, so it is built once per forward on the batch memo.
type qsaBlockFrame struct {
	blockIDs, visibleBlocks *mlx.Array
	// fill stands in for a block outside the causal history when it is
	// ranked; invalid marks the selected blocks that fall there.
	fill, invalid *mlx.Array
	queryEnds     *mlx.Array
}

type qsaBlockKey struct {
	keyLength, ratio, budget int32
	dtype                    mlx.DType
}

func qsaSharedBlockFrame(b *batch.Batch, keyLength int32, L int32, dtype mlx.DType, cfg *Config) qsaBlockFrame {
	key := qsaBlockKey{keyLength: keyLength, ratio: cfg.IndexerCompressRatio, budget: cfg.IndexerBudget, dtype: dtype}
	if cached, ok := b.Memo.Get(key); ok {
		return cached.(qsaBlockFrame)
	}
	B := int32(len(b.SeqOffsets))
	blocks := keyLength / key.ratio
	frame := qsaBlockFrame{blockIDs: mlx.Reshape(mlx.Arange(0, float64(blocks), 1, mlx.DTypeInt32), 1, 1, blocks)}

	visibleValues := make([]int32, int(B*L))
	for r, offset := range b.SeqOffsets {
		for i := range int(L) {
			visibleValues[r*int(L)+i] = offset + int32(i) + 1
		}
	}
	visibleTokens := mlx.FromValues(visibleValues, int(B), int(L), 1)
	frame.visibleBlocks = mlx.FloorDivideScalar(visibleTokens, key.ratio)
	frame.queryEnds = mlx.Reshape(visibleTokens, B, L)
	selectedCount := min(blocks, key.budget/key.ratio)
	frame.fill = mlx.AddScalar(mlx.Zeros(key.dtype, int(B), int(L), int(blocks)), -float32(math.MaxFloat32))
	frame.invalid = mlx.AddScalar(mlx.Zeros(mlx.DTypeInt32, int(B), int(L), int(selectedCount)), -1)
	b.Memo.Put(key, frame)
	return frame
}

// qsaLogicalBlocks reproduces the reference's compressed-block top-k.
// Blocks outside a query's causal history are represented by -1; queryEnds
// lets attention append the incomplete causal block without expanding the
// selected blocks into per-token indices. scores carries the indexer's raw
// per-head scores [B, heads, L, blocks]; the fused selection reads them
// directly and only the graph path pays the head reduction.
func qsaLogicalBlocks(scores *mlx.Array, b *batch.Batch, keyLength int32, cfg *Config) (selected, queryEnds *mlx.Array) {
	B, L := int32(scores.Dim(0)), int32(scores.Dim(2))
	frame := qsaSharedBlockFrame(b, keyLength, L, scores.DType(), cfg)
	ratio, budget := cfg.IndexerCompressRatio, cfg.IndexerBudget
	blocks := keyLength / ratio
	blockValid := frame.blockIDs.Less(frame.visibleBlocks)

	selectedCount := min(blocks, budget/ratio)
	if blocks > selectedCount {
		// One launch takes the top blocks straight off the raw scores; the
		// graph path reduces the heads, masks the invisible blocks and pays
		// Argpartition's full merge sort per query.
		if fused := qsaSelectBlocks(scores, frame.queryEnds, int(selectedCount), int(ratio), float32(math.Sqrt(float64(cfg.IndexerHeadDim)))); fused != nil {
			selected = fused
			blockValid = selected.Less(frame.visibleBlocks)
			selected = mlx.Where(blockValid, selected, frame.invalid).AsType(mlx.DTypeInt32)
			return selected, frame.queryEnds
		}
		reduced := mlx.DivScalar(mlx.Sum(mlx.ReLU(scores), 1, false), float32(math.Sqrt(float64(cfg.IndexerHeadDim))))
		masked := mlx.Where(blockValid, reduced, frame.fill)
		partitioned := mlx.Argpartition(mlx.Neg(masked), int(selectedCount)-1, -1)
		selected = partitioned.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(selectedCount)))
	} else {
		selected = mlx.Tile(frame.blockIDs, []int32{B, L, 1})
	}
	blockValid = selected.Less(frame.visibleBlocks)
	selected = mlx.Where(blockValid, selected, frame.invalid).AsType(mlx.DTypeInt32)
	return selected, frame.queryEnds
}

func qsaSparseAttention(q *mlx.Array, history *nn.KVHistory, blocks, queryEnds *mlx.Array, keyLength int, cfg *Config) *mlx.Array {
	// Prefill-sized chunks take the range-walking kernel; anything it declines
	// keeps the per-query kernel the indexed-attention entry dispatches to.
	if out := qsaRangeAttention(q, history.K(), history.V(), blocks, queryEnds, keyLength, int(cfg.IndexerCompressRatio), cfg.Scale); out != nil {
		return out
	}
	return mlx.IndexedBlockScaledDotProductAttention(
		q, history.K(), history.V(), blocks, queryEnds, int(cfg.IndexerCompressRatio), cfg.Scale,
	)
}
