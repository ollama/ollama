package qwen4_exp

import (
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// PLE is the model's n-gram embedding block. The checkpoint stores one logical
// table in split vocabulary shards.
type PLE struct {
	Conv      *nn.Conv1d
	KeyProj   nn.LinearLayer
	ValueProj nn.LinearLayer
	NormConv  *streamRMSNorm
	NormKey   *streamRMSNorm
	NormQuery *streamRMSNorm

	LayerMultipliers *mlx.Array
	HeadOffsets      *mlx.Array
	HeadVocabSizes   *mlx.Array
	EmbeddingShards  []nn.EmbeddingLayer
	ShardRows        int
	hostEmbedding    *hostPLETable

	// Load-time singletons: the hash chain reads one multiplier per n-gram
	// position, one modulus per head, and the EOS boundary is fixed. Building
	// them per forward cost ~50 uploads a round.
	MultiplierScales []*mlx.Array
	// NgramModuli is [n-gram sizes, heads per n-gram]: every head's modulus
	// for one n-gram size in a row, so one remainder serves them all.
	NgramModuli *mlx.Array
	EOSBoundary *mlx.Array

	// hostHash mirrors the graph-side hash on the host, so the host-backed
	// table's rows can be staged before the forward's graph is built instead
	// of read back from it.
	hostHash *pleHostHash

	// preStaged is the stage the runner kicked for the forward this model
	// expects next (pipeline.PrefetchPLE); that forward adopts it when its
	// row IDs match, else the stage is abandoned. MLX-thread access only.
	preStaged *pleStageTicket
}

func (m *Model) loadPLE(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string) (*PLE, error) {
	p := &PLE{}
	var err error
	convWeight, err := requiredArray(tensors, prefix+".conv1d.weight", prefix+".conv1d")
	if err != nil {
		return nil, err
	}
	if convWeight.NumDims() != 3 || convWeight.Dim(1) != 1 || convWeight.Dim(2) != int(m.PLEConvKernelSize) {
		return nil, fmt.Errorf("%s.conv1d has shape %v, want [%d, 1, %d]", prefix, convWeight.Dims(), m.HCCount*m.HiddenSize, m.PLEConvKernelSize)
	}
	convWeight = mlx.Transpose(convWeight, 0, 2, 1)
	p.Conv = nn.NewConv1d(convWeight, nil, 1, 0, m.NGramSize, m.HCCount*m.HiddenSize)
	if p.KeyProj, err = requiredLinear(linears, prefix+".key_proj"); err != nil {
		return nil, err
	}
	if p.ValueProj, err = requiredLinear(linears, prefix+".value_proj"); err != nil {
		return nil, err
	}
	if p.NormConv, err = loadStreamNorm(tensors, prefix+".norm_conv", m.Config); err != nil {
		return nil, err
	}
	if p.NormKey, err = loadStreamNorm(tensors, prefix+".norm_key", m.Config); err != nil {
		return nil, err
	}
	if p.NormQuery, err = loadStreamNorm(tensors, prefix+".norm_query", m.Config); err != nil {
		return nil, err
	}
	if p.LayerMultipliers, err = requiredArray(tensors, prefix+".ple_embedding.layer_multipliers"); err != nil {
		return nil, err
	}
	if p.HeadOffsets, err = requiredArray(tensors, prefix+".ple_embedding.ngram_heads_offsets"); err != nil {
		return nil, err
	}
	if p.HeadVocabSizes, err = requiredArray(tensors, prefix+".ple_embedding.ngram_heads_vocab_sizes"); err != nil {
		return nil, err
	}

	p.initHashConstants(m.Config)
	p.initHostHash(m.Config)

	if table := m.hostPLE[prefix]; table != nil {
		p.hostEmbedding = table
		p.ShardRows = table.rows
		return p, nil
	}

	p.EmbeddingShards = make([]nn.EmbeddingLayer, m.SplitNGramParts)
	for i := range m.SplitNGramParts {
		path := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d", prefix, i)
		weight, err := requiredArray(tensors, path+".weight")
		if err != nil {
			return nil, err
		}
		if i == 0 {
			p.ShardRows = weight.Dim(0)
		} else if weight.Dim(0) != p.ShardRows {
			return nil, fmt.Errorf("%s has %d rows, want %d", path, weight.Dim(0), p.ShardRows)
		}
		p.EmbeddingShards[i] = model.MakeEmbeddingLayer(tensors, path, m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
		if p.EmbeddingShards[i] == nil {
			return nil, fmt.Errorf("missing embedding %q", path)
		}
	}
	return p, nil
}

// initHashConstants builds the per-position multipliers, the head moduli and
// the EOS boundary once, at load. A forward would otherwise upload each of
// them per n-gram head.
func (p *PLE) initHashConstants(cfg *Config) {
	p.MultiplierScales = make([]*mlx.Array, cfg.NGramSize)
	for k := range cfg.NGramSize {
		p.MultiplierScales[k] = mlx.Take(p.LayerMultipliers, mlx.FromValue(int(k)), 0)
	}
	heads := (cfg.NGramSize - 1) * cfg.HeadsPerNGram
	moduli := make([]*mlx.Array, heads)
	for head := range heads {
		moduli[head] = mlx.Take(p.HeadVocabSizes, mlx.FromValue(int(head)), 0)
	}
	p.NgramModuli = mlx.Reshape(mlx.Stack(moduli, 0), cfg.NGramSize-1, cfg.HeadsPerNGram)
	p.EOSBoundary = mlx.FromValues([]int64{cfg.EOSTokenID}, 1)
}

// pleHostHash is the hash chain's host mirror: the same multipliers, moduli,
// offsets and EOS window the graph-side hash (PLE.hashes) applies, computed
// in Go so a forward's row IDs are known before its graph is built.
type pleHostHash struct {
	multipliers []int64
	moduli      []int64 // one per head, n-gram sizes consecutive
	offsets     []int64 // one per head
	ngram       int
	perGram     int
	eos         int64
}

func (p *PLE) initHostHash(cfg *Config) {
	p.hostHash = &pleHostHash{
		multipliers: int64Values(p.LayerMultipliers),
		moduli:      int64Values(p.HeadVocabSizes),
		offsets:     int64Values(p.HeadOffsets),
		ngram:       int(cfg.NGramSize),
		perGram:     int(cfg.HeadsPerNGram),
		eos:         cfg.EOSTokenID,
	}
}

// int64Values reads an integral tensor's values as int64, converting like the
// graph's type promotion does.
func int64Values(a *mlx.Array) []int64 {
	if a.DType() != mlx.DTypeInt64 {
		a = a.AsType(mlx.DTypeInt64)
	}
	return a.Int64s()
}

// pleFloorMod is the remainder the graph's Remainder op computes: the sign of
// the divisor, as numpy defines it.
func pleFloorMod(a, b int64) int64 {
	r := a % b
	if r != 0 && (r < 0) != (b < 0) {
		r += b
	}
	return r
}

// ids computes the global row IDs of one sequence's tokens: one ID per head
// per row, row-major, exactly the values the graph-side hash produces. A
// history shorter than the n-gram window stands for a sequence that starts
// inside it, which cuts the window as an EOS does.
func (h *pleHostHash) ids(history []int64, tokens []int32) []int32 {
	heads := len(h.moduli)
	out := make([]int32, len(tokens)*heads)
	window := make([]int64, h.ngram)
	for r, token := range tokens {
		cut := false
		window[0] = int64(token)
		for back := 1; back < h.ngram; back++ {
			at := len(history) + r - back
			previous := h.eos
			if at >= 0 {
				// The window runs back over the joined history and tokens; a
				// position before the sequence cuts it like an EOS does.
				if at < len(history) {
					previous = history[at]
				} else {
					previous = int64(tokens[at-len(history)])
				}
				cut = cut || previous == h.eos
			} else {
				cut = true
			}
			if cut {
				window[back] = h.eos
			} else {
				window[back] = previous
			}
		}
		row := out[r*heads:]
		for gram := 2; gram <= h.ngram; gram++ {
			mixed := window[0] * h.multipliers[0]
			for j := 1; j < gram; j++ {
				mixed ^= window[j] * h.multipliers[j]
			}
			for g := range h.perGram {
				head := (gram-2)*h.perGram + g
				row[head] = int32(pleFloorMod(mixed, h.moduli[head]) + h.offsets[head])
			}
		}
	}
	return out
}

func (p *PLE) NewCache(cfg *Config) *engramCache {
	return newEngramCache(int(cfg.NGramSize-1), int((cfg.PLEConvKernelSize-1)*cfg.NGramSize), int(cfg.HCCount*cfg.HiddenSize), cfg.EOSTokenID)
}

func (p *PLE) hashes(b *batch.Batch, history *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	tokens := b.InputIDs.AsType(mlx.DTypeInt64)
	joined := mlx.Concatenate([]*mlx.Array{history, tokens}, 1)
	length := b.InputIDs.Dim(1)
	shifts := make([]*mlx.Array, cfg.NGramSize)
	eos := p.EOSBoundary
	for k := range cfg.NGramSize {
		start := int(cfg.NGramSize - 1 - k)
		shifts[k] = joined.Slice(mlx.Slice(), mlx.Slice(start, start+length))
		for previous := int32(1); previous <= k; previous++ {
			start := int(cfg.NGramSize - 1 - previous)
			boundary := joined.Slice(mlx.Slice(), mlx.Slice(start, start+length))
			shifts[k] = mlx.Where(boundary.Equal(eos), eos, shifts[k])
		}
	}

	// Every head of one n-gram size takes the remainder of the same mix. The
	// mixes stack next to a [sizes, heads] modulus table so one remainder
	// covers all heads; flattened, the heads keep their order.
	mixes := make([]*mlx.Array, 0, cfg.NGramSize-1)
	for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
		mix := mlx.Mul(shifts[0], p.MultiplierScales[0])
		for k := int32(1); k < ngram; k++ {
			mix = mix.BitwiseXor(mlx.Mul(shifts[k], p.MultiplierScales[k]))
		}
		mixes = append(mixes, mix)
	}
	hashes := mlx.Stack(mixes, 2).ExpandDims(-1).Remainder(p.NgramModuli)
	hashes = mlx.Reshape(hashes, int32(hashes.Dim(0)), int32(hashes.Dim(1)), int32(hashes.Dim(2)*hashes.Dim(3)))
	return mlx.Add(hashes, p.HeadOffsets), tokens
}

// hostIDs computes the batch's n-gram row IDs on the host with the gather's
// [B, L, heads] shape: a packed batch's per request, concatenated like its
// rows.
func (p *PLE) hostIDs(b *batch.Batch, tokens engramState, cfg *Config) ([]int32, []int) {
	rows, ok := packedRows(b, tokens)
	if !ok {
		return p.hostIDsSolo(b, tokens, cfg)
	}
	var ids []int32
	var heads int
	for i, row := range rows {
		rowIDs, shape := p.hostIDsSolo(b.Row(i), row, cfg)
		ids, heads = append(ids, rowIDs...), shape[len(shape)-1]
	}
	return ids, append(b.InputIDs.Dims(), heads)
}

// globalIDs computes the batch's n-gram row IDs on the graph: a packed
// batch's per request, concatenated like its rows.
func (p *PLE) globalIDs(b *batch.Batch, tokens engramState, cfg *Config) *mlx.Array {
	rows, ok := packedRows(b, tokens)
	if !ok {
		hashes, _ := p.hashes(b, tokens.get(b), cfg)
		return hashes
	}
	rowHashes := make([]*mlx.Array, len(rows))
	for i, row := range rows {
		rowHashes[i], _ = p.hashes(b.Row(i), row.get(b.Row(i)), cfg)
	}
	return mlx.Concatenate(rowHashes, 1)
}

// hostIDsSolo computes a rectangular batch's n-gram row IDs on the host — the
// values the graph-side hash produces, without waiting for the device — with
// the gather's [B, L, heads] shape.
func (p *PLE) hostIDsSolo(b *batch.Batch, tokens engramState, cfg *Config) ([]int32, []int) {
	heads := int((cfg.NGramSize - 1) * cfg.HeadsPerNGram)
	history := tokens.get(b).Int64s()
	width := len(history) / b.InputIDs.Dim(0)
	ids := make([]int32, 0, b.InputIDs.Size()*heads)
	inputIDs := b.InputIDs
	if inputIDs.DType() != mlx.DTypeInt32 {
		inputIDs = inputIDs.AsType(mlx.DTypeInt32)
	}
	values := inputIDs.Ints()
	length := b.InputIDs.Dim(1)
	for row := range b.InputIDs.Dim(0) {
		ids = append(ids, p.hostHash.ids(history[row*width:(row+1)*width], values[row*length:(row+1)*length])...)
	}
	return ids, append(b.InputIDs.Dims(), heads)
}

// prefetchRows pre-stages the n-gram rows a forward over tokens will read,
// given the token stream immediately preceding them, and leaves the ticket in
// preStaged: the stage runs off the MLX thread, and the forward that follows
// adopts it when its row IDs match.
func (p *PLE) prefetchRows(history, tokens []int32) {
	if len(tokens) == 0 {
		return
	}
	hash := p.hostHash
	past := history
	if window := hash.ngram - 1; len(past) > window {
		past = past[len(past)-window:]
	}
	values := make([]int64, len(past))
	for j, token := range past {
		values[j] = int64(token)
	}
	ids := hash.ids(values, tokens)
	p.preStaged = p.hostEmbedding.startStage(ids, []int{1, len(tokens), len(ids) / len(tokens)})
}

// kickStage starts this forward's row stage: the n-gram IDs depend only on the
// batch's tokens and the caches' histories, so a forward that kicks the stage
// before its layers build finds the reads done when it reaches the PLE layer.
// A pre-stage the runner kicked (PrefetchPLE) is adopted when its IDs match;
// any other forward, such as another request's decode between prefill
// chunks, leaves it for the chunk it was kicked for.
func (p *PLE) kickStage(b *batch.Batch, tokens engramState, cfg *Config) *pleStageTicket {
	if p.hostEmbedding == nil {
		return nil
	}
	ids, shape := p.hostIDs(b, tokens, cfg)
	if ticket := p.preStaged; ticket != nil && slices.Equal(ids, ticket.ids) {
		p.preStaged = nil
		ticket.adopt()
		return ticket
	}
	return p.hostEmbedding.startStage(ids, shape)
}

// lookup gathers the embedding rows the batch's n-grams name: staged from the
// host-backed table's files when the checkpoint's is NVFP4, else gathered
// from the resident shards. A kicked stage is consumed; without one the stage
// runs and waits here, as the inline gather did.
func (p *PLE) lookup(b *batch.Batch, tokens engramState, cfg *Config, staged *pleStageTicket) *mlx.Array {
	if p.hostEmbedding != nil {
		if staged == nil {
			staged = p.kickStage(b, tokens, cfg)
		}
		return p.hostEmbedding.lookupStaged(staged)
	}
	return p.residentGather(p.globalIDs(b, tokens, cfg))
}

// residentGather gathers the rows globalIDs name from the resident shards.
func (p *PLE) residentGather(globalIDs *mlx.Array) *mlx.Array {
	rows := mlx.FromValues([]int64{int64(p.ShardRows)}, 1)
	shardIDs := globalIDs.FloorDivide(rows)
	localIDs := globalIDs.Remainder(rows)
	zeroID := mlx.FromValues([]int64{0}, 1)

	// The checkpoint partitions one logical table into equal contiguous row
	// shards; gather each shard and mask out rows belonging to the others.
	var result *mlx.Array
	for i, embedding := range p.EmbeddingShards {
		mask := shardIDs.Equal(mlx.FromValues([]int64{int64(i)}, 1))
		indices := mlx.Where(mask, localIDs, zeroID)
		values := embedding.Forward(indices)
		values = mlx.Mul(values, mlx.ExpandDims(mask, -1).AsType(values.DType()))
		if result == nil {
			result = values
		} else {
			result = mlx.Add(result, values)
		}
	}
	return result
}

// gateValue runs the gate and value path the Engram forwards share: the key
// and query projections, the gate they score, the gated value projection and
// the conv input it norms.
func (p *PLE) gateValue(embeddings, streams *mlx.Array, B, L int32, cfg *Config) (value, convInput *mlx.Array) {
	key := mlx.Reshape(p.KeyProj.Forward(embeddings), B, L, cfg.HCCount, cfg.HiddenSize)
	key = p.NormKey.Forward(key, cfg.RMSNormEps)
	query := p.NormQuery.Forward(streams, cfg.RMSNormEps)
	gate := mlx.DivScalar(mlx.Sum(mlx.Mul(key, query), -1, false), float32(math.Sqrt(float64(cfg.HiddenSize))))
	gate = mlx.Mul(mlx.Maximum(gate.Abs(), mlx.NewScalarArray(1e-6)).Sqrt(), gate.Sign())
	gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)

	value = mlx.ExpandDims(p.ValueProj.Forward(embeddings), 2)
	value = mlx.Mul(gate, value)
	convInput = p.NormConv.Forward(value, cfg.RMSNormEps)
	convInput = mlx.Reshape(convInput, B, L, cfg.HCCount*cfg.HiddenSize)
	return value, convInput
}

// Forward implements the published Engram dataflow against the checkpoint's
// fused four-stream projections and split embedding table. A kicked stage is
// consumed by the embedding lookup; nil stages inline.
func (p *PLE) Forward(hidden *mlx.Array, b *batch.Batch, tokens engramState, cfg *Config, staged *pleStageTicket) *mlx.Array {
	if rows, ok := packedRows(b, tokens); ok {
		return p.forwardRagged(hidden, b, tokens, rows, cfg, staged)
	}
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	inputIDs := b.InputIDs.AsType(mlx.DTypeInt64)
	embeddings := p.lookup(b, tokens, cfg, staged)
	embeddings = mlx.Reshape(embeddings, B, L, cfg.HiddenSize)

	value, convInput := p.gateValue(embeddings, streams, B, L, cfg)
	convHistory := tokens.getConvHistory(b, convInput.DType())
	conv := p.Conv.Forward(mlx.Concatenate([]*mlx.Array{convHistory, convInput}, 1))
	conv = mlx.Reshape(mlx.SiLU(conv), B, L, cfg.HCCount, cfg.HiddenSize)

	tokens.put(b, inputIDs, convInput)
	return mlx.Reshape(mlx.Add(value, conv), B, L, cfg.HCCount*cfg.HiddenSize).AsType(hidden.DType())
}

// forwardRagged runs a packed forward's request-owned parts per request: the
// n-gram hashes read each request's own token segment and history row, and
// the convolution starts from its own conv tail, landing in its own cache
// exactly as its solo forward would. The embedding lookup, projections, gate
// and the value path stay packed over the concatenated rows.
func (p *PLE) forwardRagged(hidden *mlx.Array, b *batch.Batch, tokens engramState, rows []*engramCache, cfg *Config, staged *pleStageTicket) *mlx.Array {
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	rowIDs := make([]*mlx.Array, len(rows))
	for i := range rows {
		rowIDs[i] = b.Row(i).InputIDs.AsType(mlx.DTypeInt64)
	}
	embeddings := p.lookup(b, tokens, cfg, staged)
	embeddings = mlx.Reshape(embeddings, B, L, cfg.HiddenSize)

	value, convInput := p.gateValue(embeddings, streams, B, L, cfg)

	convs := make([]*mlx.Array, len(rows))
	for i, engram := range rows {
		bi := b.Row(i)
		row := b.RowSlice(convInput, i, 1)
		convHistory := engram.getConvHistory(bi, convInput.DType())
		conv := p.Conv.Forward(mlx.Concatenate([]*mlx.Array{convHistory, row}, 1))
		convs[i] = mlx.Reshape(mlx.SiLU(conv), 1, int32(row.Dim(1)), cfg.HCCount, cfg.HiddenSize)
		engram.put(bi, rowIDs[i], row)
	}
	conv := mlx.Concatenate(convs, b.RowConcatenateAxis(1))

	return mlx.Reshape(mlx.Add(value, conv), B, L, cfg.HCCount*cfg.HiddenSize).AsType(hidden.DType())
}

// packedRows returns per-request engram caches for a multi-request forward:
// packed rows, or an equal-length rectangular verify (L>1). Those forwards
// must keep each request's n-gram IDs and conv tails isolated (#20402).
func packedRows(b *batch.Batch, tokens engramState) ([]*engramCache, bool) {
	rows, ok := tokens.(cache.RowCaches)
	if !ok {
		return nil, false
	}
	owners := rows.RowCaches()
	if len(owners) == 0 {
		return nil, false
	}
	if !b.Packed() {
		_, length := b.Rows()
		if len(owners) < 2 || length < 2 {
			return nil, false
		}
	}
	engrams := make([]*engramCache, len(owners))
	for i, row := range owners {
		engrams[i] = row.(*engramCache)
	}
	return engrams, true
}
