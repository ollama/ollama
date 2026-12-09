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

	// Load-time singletons: the hash chain reads one multiplier and one modulus
	// per head, and the EOS boundary is fixed. Building them per forward cost
	// ~50 uploads a round.
	MultiplierScales []*mlx.Array
	HeadModuli       []*mlx.Array
	EOSBoundary      *mlx.Array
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

// initHashConstants builds the per-head multipliers, moduli and the EOS
// boundary once, at load. A forward would otherwise upload each of them per
// n-gram head.
func (p *PLE) initHashConstants(cfg *Config) {
	p.MultiplierScales = make([]*mlx.Array, cfg.NGramSize)
	for k := range cfg.NGramSize {
		p.MultiplierScales[k] = mlx.Take(p.LayerMultipliers, mlx.FromValue(int(k)), 0)
	}
	heads := (cfg.NGramSize - 1) * cfg.HeadsPerNGram
	p.HeadModuli = make([]*mlx.Array, heads)
	for head := range heads {
		p.HeadModuli[head] = mlx.Take(p.HeadVocabSizes, mlx.FromValue(int(head)), 0)
	}
	p.EOSBoundary = mlx.FromValues([]int64{cfg.EOSTokenID}, 1)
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

	hashes := make([]*mlx.Array, 0, (cfg.NGramSize-1)*cfg.HeadsPerNGram)
	head := 0
	for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
		mix := mlx.Mul(shifts[0], p.MultiplierScales[0])
		for k := int32(1); k < ngram; k++ {
			mix = mix.BitwiseXor(mlx.Mul(shifts[k], p.MultiplierScales[k]))
		}
		for range cfg.HeadsPerNGram {
			hashes = append(hashes, mix.Remainder(p.HeadModuli[head]))
			head++
		}
	}
	return mlx.Add(mlx.Stack(hashes, 2), p.HeadOffsets), tokens
}

func (p *PLE) lookup(globalIDs *mlx.Array) *mlx.Array {
	if p.hostEmbedding != nil {
		return p.hostEmbedding.lookup(globalIDs)
	}

	rows := mlx.FromValues([]int64{int64(p.ShardRows)}, 1)
	shardIDs := globalIDs.FloorDivide(rows)
	localIDs := globalIDs.Remainder(rows)
	zeroID := mlx.FromValues([]int64{0}, 1)

	// The checkpoint partitions one logical table into equal contiguous row
	// shards. Non-NVFP4 tables remain resident: gather each shard and mask out
	// rows belonging to the others. NVFP4 tables use the host-backed path above.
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
// fused four-stream projections and split embedding table.
func (p *PLE) Forward(hidden *mlx.Array, b *batch.Batch, tokens engramState, cfg *Config) *mlx.Array {
	if rows, ok := tokens.(cache.RowCaches); ok && b.Packed() {
		return p.forwardRagged(hidden, b, rows.RowCaches(), cfg)
	}
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	hashes, inputIDs := p.hashes(b, tokens.get(b), cfg)
	embeddings := p.lookup(hashes)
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
func (p *PLE) forwardRagged(hidden *mlx.Array, b *batch.Batch, rows []cache.Cache, cfg *Config) *mlx.Array {
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	engrams := make([]*engramCache, len(rows))
	rowIDs := make([]*mlx.Array, len(rows))
	for i, row := range rows {
		engram := row.(*engramCache)
		bi := b.Row(i)
		rowIDs[i] = bi.InputIDs.AsType(mlx.DTypeInt64)
		engrams[i] = engram
	}
	embeddings := p.lookupRagged(b, engrams, cfg)
	embeddings = mlx.Reshape(embeddings, B, L, cfg.HiddenSize)

	value, convInput := p.gateValue(embeddings, streams, B, L, cfg)

	convs := make([]*mlx.Array, len(engrams))
	for i, engram := range engrams {
		bi := b.Row(i)
		row := b.RowSlice(convInput, i, 1)
		convHistory := engram.getConvHistory(bi, convInput.DType())
		conv := p.Conv.Forward(mlx.Concatenate([]*mlx.Array{convHistory, row}, 1))
		convs[i] = mlx.Reshape(mlx.SiLU(conv), 1, int32(row.Dim(1)), cfg.HCCount, cfg.HiddenSize)
		engram.put(bi, rowIDs[i], row)
	}
	conv := mlx.Concatenate(convs, 1)

	return mlx.Reshape(mlx.Add(value, conv), B, L, cfg.HCCount*cfg.HiddenSize).AsType(hidden.DType())
}

// lookupRagged gathers a packed forward's embedding rows: each request's own
// n-gram hashes, concatenated like the packed rows and gathered through the
// lookup the solo path uses.
func (p *PLE) lookupRagged(b *batch.Batch, engrams []*engramCache, cfg *Config) *mlx.Array {
	rowHashes := make([]*mlx.Array, len(engrams))
	for i, engram := range engrams {
		rowHashes[i], _ = p.hashes(b.Row(i), engram.get(b.Row(i)), cfg)
	}
	return p.lookup(mlx.Concatenate(rowHashes, 1))
}
