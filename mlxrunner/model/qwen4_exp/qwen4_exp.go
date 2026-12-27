// Package qwen4_exp implements the Qwen 4 MLX model family.
package qwen4_exp

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() {
	model.Register("Qwen4ExpForConditionalGeneration", NewModel)
	model.Register("Qwen4MoeForConditionalGeneration", NewModel)
	model.RegisterHostBackedTensors("Qwen4ExpForConditionalGeneration", HostBackedTensorNames)
	model.RegisterHostBackedTensors("Qwen4MoeForConditionalGeneration", HostBackedTensorNames)
}

// Qwen4 MoE checkpoints keep the publisher's tiktoken tokenizer at the root and
// the HF-compatible tokenizer.json only under tokenizer-compat/.
const compatTokenizerPath = "tokenizer-compat/tokenizer.json"

const (
	// forwardDispatchChunk is how many decoder layers are built before the
	// completed group is dispatched to the GPU. Smaller groups overlap more
	// of the host build; 4 keeps the dispatch count down.
	forwardDispatchChunk = 4
	// forwardDispatchRows bounds the dispatch-ahead path to decode-sized
	// batches; prefill keeps a single graph. Verify forwards carry up to
	// 8 rows per request (dflash2Depth + 1), so 40 covers a shared verify
	// of up to five concurrent requests, whose single-graph build would
	// otherwise leave the GPU idle behind the host; wider shared verifies
	// keep the single graph.
	forwardDispatchRows = 40
)

// loadTokenizer prefers the root tokenizer.json, then the compatibility
// tokenizer, then native ranks, matching the importer's selection order.
func loadTokenizer(root *model.Root, configData []byte, vocabSize int) (*tokenizer.Tokenizer, error) {
	if _, ok := root.Manifest.ConfigLayer("tokenizer.json"); ok {
		return root.LoadTokenizer(configData)
	}
	config := &tokenizer.TokenizerConfig{ConfigJSON: configData}
	if data, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		config.GenerationConfigJSON = data
	}
	if data, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		config.TokenizerConfigJSON = data
	}
	_, hasCompat := root.Manifest.ConfigLayer(compatTokenizerPath)
	if _, ok := root.Manifest.ConfigLayer("tiktoken.json"); !hasCompat && ok {
		var source struct {
			Ranks []byte `json:"ranks"`
		}
		if err := root.Manifest.ReadConfigJSON("tiktoken.json", &source); err != nil {
			return nil, fmt.Errorf("read Qwen4 tokenizer ranks: %w", err)
		}
		const pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
		tok, err := tokenizer.LoadTiktoken(source.Ranks, pattern, 276, config)
		if err != nil {
			return nil, fmt.Errorf("load Qwen4 native tokenizer: %w", err)
		}
		if tok.VocabSize() != vocabSize {
			return nil, fmt.Errorf("Qwen4 tokenizer vocabulary size %d does not match checkpoint size %d", tok.VocabSize(), vocabSize)
		}
		for _, marker := range []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>"} {
			if _, ok := tok.GetSpecialToken(marker); !ok {
				return nil, fmt.Errorf("Qwen4 tokenizer is missing special token %q", marker)
			}
		}
		return tok, nil
	}
	data, err := root.Manifest.ReadConfig(compatTokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(data, config)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer: %w", err)
	}
	return tok, nil
}

var (
	_ model.Model               = (*Model)(nil)
	_ model.SkippedTensorsModel = (*Model)(nil)
	_ model.PLEPrefetcher       = (*Model)(nil)
	_ model.SelfDraft           = (*Model)(nil)
	_ model.DraftModel          = (*mtpDraft)(nil)
	_ model.MediaModel          = (*Model)(nil)
)

// Model carries the validated architecture and tokenizer.
type Model struct {
	EmbedTokens nn.EmbeddingLayer
	Layers      []*Layer
	OutputMixer *hyperConnection
	LMHead      nn.LinearLayer
	MTP         *MTPHead
	Vision      *qwen3_5.VisionAdapter

	*Config
	tok             *tokenizer.Tokenizer
	quantBits       int
	quantGroup      int
	quantMode       string
	tensorQuant     map[string]*model.TensorQuantInfo
	configData      []byte
	hostPLE         map[string]*hostPLETable
	numCaches       int
	auxHiddenLayers []int
	tapLayerInputs  bool
	hostPLELayers   []int
}

// NewModel validates the publisher config before constructing runtime state.
func NewModel(root *model.Root) (model.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}

	tok, err := loadTokenizer(root, configData, int(cfg.VocabSize))
	if err != nil {
		return nil, err
	}
	group, bits, mode, tensorQuant := root.Quantization()
	hostPLE, err := openHostPLETables(root, &cfg, pleCacheRows)
	if err != nil {
		return nil, fmt.Errorf("open host-backed PLE: %w", err)
	}
	return &Model{
		Config:      &cfg,
		Layers:      make([]*Layer, cfg.NumHiddenLayers),
		tok:         tok,
		quantBits:   bits,
		quantGroup:  group,
		quantMode:   mode,
		tensorQuant: tensorQuant,
		configData:  configData,
		hostPLE:     hostPLE,
	}, nil
}

// Close releases the host-backed PLE mappings when the runner unloads the model.
func (m *Model) Close() error {
	return closeHostPLETables(m.hostPLE)
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	linears := model.NewLinearFactory(tensors, m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
	var err error
	m.EmbedTokens = model.MakeEmbeddingLayer(tensors, "model.language_model.embed_tokens", m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant)
	if m.EmbedTokens == nil {
		return fmt.Errorf("missing embedding weight")
	}
	if m.LMHead, err = requiredLinear(linears, "lm_head"); err != nil {
		return err
	}
	if m.OutputMixer, err = loadHyperConnection(linears, tensors, "model.language_model.hyper_connection_mixer", false, m.Config); err != nil {
		return err
	}

	m.numCaches = len(m.Layers)
	for i := range m.Layers {
		prefix := fmt.Sprintf("model.language_model.layers.%d", i)
		if m.Layers[i], err = m.loadLayer(linears, tensors, prefix, m.LayerTypes[i], i); err != nil {
			return fmt.Errorf("load layer %d: %w", i, err)
		}
		layer := m.Layers[i]
		if layer.Attention != nil {
			layer.indexerCache = m.numCaches
			m.numCaches++
		}
		if layer.PLE != nil {
			layer.pleCache = m.numCaches
			m.numCaches++
			if layer.PLE.hostEmbedding != nil {
				m.hostPLELayers = append(m.hostPLELayers, i)
			}
		}
	}
	if m.MTP, err = m.loadMTP(linears, tensors); err != nil {
		return fmt.Errorf("load MTP: %w", err)
	}
	m.Vision, err = qwen3_5.NewVisionAdapter(m.configData, tensors, qwen3_5.VisionAdapterConfig{
		HiddenSize:   m.HiddenSize,
		RopeDim:      m.RopeDim,
		RopeTheta:    m.RopeParameters.RopeTheta,
		MropeSection: m.RopeParameters.MRoPESection,
		QuantGroup:   m.quantGroup,
		QuantBits:    m.quantBits,
		QuantMode:    m.quantMode,
		TensorQuant:  m.tensorQuant,
	})
	if err != nil {
		return fmt.Errorf("load vision tower: %w", err)
	}

	return nil
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, m.numCaches)
	convTail := m.LinearConvKernelDim - 1
	convDim := 2*m.LinearNumKeyHeads*m.LinearKeyHeadDim + m.LinearNumValueHeads*m.LinearValueHeadDim
	for i, layer := range m.Layers {
		if layer.Linear != nil {
			caches[i] = cache.NewRecurrentCache(convTail, convDim, m.LinearNumValueHeads, m.LinearValueHeadDim, m.LinearKeyHeadDim)
		} else {
			caches[i] = cache.NewKVCache()
			// QSA retains raw index keys and exact 3-axis positions separately
			// from the attention's rotated keys and values, and derives the
			// compressed keys attention reads from them as runs complete.
			caches[layer.indexerCache] = newQSAIndexCache(layer.Attention.Indexer, m.Config)
		}
		if layer.PLE != nil {
			caches[layer.pleCache] = layer.PLE.NewCache(m.Config)
		}
	}
	return caches
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	// The runner may append draft caches; only the target's slots belong here.
	if len(caches) != 0 && len(caches) < m.numCaches {
		panic(fmt.Sprintf("Qwen cache count = %d, need at least %d", len(caches), m.numCaches))
	}
	L := int32(b.InputIDs.Dim(1))
	// A decode-sized batch builds its graph far faster than the GPU can run it,
	// so groups of layers are dispatched as they are built. Prefill-sized
	// batches keep one graph: their build is amortized over many more tokens.
	// Decode always continues a history; a row at offset 0 is a fresh prompt or
	// the load-time shape pass, which must stay unevaluated.
	dispatchAhead := int32(b.InputIDs.Dim(0))*L <= forwardDispatchRows && !slices.Contains(b.SeqOffsets, 0)
	var mrope []int32
	if m.Vision != nil {
		mrope = m.Vision.RopePositions(b, L)
	}
	embedding := m.EmbedTokens.Forward(b.InputIDs)
	if len(b.Media) > 0 {
		embedding = m.Vision.ScatterMedia(embedding, b, 0)
	}
	rope := newRopeTables(m.Config, canonicalRopePositionRows(b, L, mrope), embedding.DType())
	hidden := expandStreams(embedding, m.Config)

	// The streamed PLE tables' stages read only the batch's tokens and the
	// caches' histories, so kick them before the first layer builds: the
	// reads run off this thread and overlap the layers built before the PLE
	// layer, which waits on the finished result instead of staging inline.
	pleStaged := m.kickPLEStages(b, caches)
	taps := m.newTaps()
	for i, layer := range m.Layers {
		if layer.PLE != nil {
			var tokens engramState
			if len(caches) > 0 {
				tokens = caches[layer.pleCache].(engramState)
			} else {
				temporary := layer.PLE.NewCache(m.Config)
				defer temporary.Free()
				tokens = temporary
			}
			// The layers built so far go out first, and the GPU runs them
			// while the host builds the PLE's projections.
			if dispatchAhead {
				mlx.AsyncEval(hidden)
			}
			var staged *pleStageTicket
			if pleStaged != nil {
				staged = pleStaged[i]
			}
			hidden = mlx.Add(hidden, layer.PLE.Forward(hidden, b, tokens, m.Config, staged))
		}
		var c, side cache.Layer
		if len(caches) > 0 {
			c = caches[i]
			if layer.Attention != nil {
				side = caches[layer.indexerCache]
			}
		}
		var input *mlx.Array
		hidden, input = layer.Forward(hidden, b, c, side, rope, m.Config)
		taps.layer(i, input, hidden)
		// A layer carrying the host-backed embedding is its own boundary: the
		// layers after it reach the GPU sooner than a full chunk would.
		if dispatchAhead && (layer.PLE != nil || (i+1)%forwardDispatchChunk == 0) && i+1 < len(m.Layers) {
			// Dispatch this group now: the next group's host build overlaps the
			// GPU running it, so a decode round's graph build does not leave the
			// GPU idle behind a single monolithic eval.
			mlx.AsyncEval(hidden)
		}
	}
	multiHidden := hidden
	hidden = m.OutputMixer.Reduce(multiHidden, m.Config)
	if features := taps.finish(hidden); len(features) > 0 {
		return hidden, mlx.Concatenate(features, -1)
	}
	return hidden, multiHidden
}

// layerTaps collects a block drafter's view of the tapped layers' outputs.
// Drafts trained on the layer output read the mean of its residual streams;
// drafts trained on the next layer's input read the single stream that
// layer's attention connection mixes, or the final mixer's output after the
// last layer, taken as the forward computes them.
type layerTaps struct {
	ids      []int
	inputs   bool
	cfg      *Config
	pending  bool
	features []*mlx.Array
}

func (m *Model) newTaps() *layerTaps {
	return &layerTaps{ids: m.auxHiddenLayers, inputs: m.tapLayerInputs, cfg: m.Config}
}

// layer records layer i, given the stream its attention connection mixed
// from the incoming residual and the layer's output streams.
func (t *layerTaps) layer(i int, input, output *mlx.Array) {
	if t.pending {
		t.features = append(t.features, input)
		t.pending = false
	}
	if !slices.Contains(t.ids, i) {
		return
	}
	if t.inputs {
		t.pending = true
		return
	}
	dims := output.Dims()
	streams := mlx.Reshape(output, int32(dims[0]), int32(dims[1]), t.cfg.HCCount, t.cfg.HiddenSize)
	t.features = append(t.features, mlx.Mean(streams, 2, false))
}

// finish returns the features, given the final mixer's output for a tap on
// the last layer.
func (t *layerTaps) finish(mixed *mlx.Array) []*mlx.Array {
	if t.pending {
		t.features = append(t.features, mixed)
	}
	return t.features
}

func (m *Model) Unembed(hidden *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(hidden)
}

// kickPLEStages starts the streamed PLE tables' row stages for this batch,
// one ticket per layer index. A load-time shape pass (no caches) stages
// inline instead.
func (m *Model) kickPLEStages(b *batch.Batch, caches []cache.Layer) []*pleStageTicket {
	if len(m.hostPLELayers) == 0 || len(caches) == 0 {
		return nil
	}
	tickets := make([]*pleStageTicket, len(m.Layers))
	for _, i := range m.hostPLELayers {
		layer := m.Layers[i]
		tickets[i] = layer.PLE.kickStage(b, caches[layer.pleCache].(engramState), m.Config)
	}
	return tickets
}

// PrefetchPLE pre-stages the n-gram rows the next forward will read for
// tokens, given the token stream immediately preceding them: the stage runs
// now, overlapping the work before that forward, whose PLE layer adopts it
// when its row IDs match. A pre-stage that never matches is abandoned; its
// reads complete harmlessly and fill the cache.
func (m *Model) PrefetchPLE(history, tokens []int32) {
	for _, i := range m.hostPLELayers {
		m.Layers[i].PLE.prefetchRows(history, tokens)
	}
}

// NumLayers is the depth a block drafter's tap ids are validated against.
func (m *Model) NumLayers() int { return len(m.Layers) }

// SetAuxHiddenLayers taps the listed layers, which Forward then returns
// concatenated as the draft-conditioning features in place of the
// multi-stream hidden the MTP head consumes; only one draft ever loads.
func (m *Model) SetAuxHiddenLayers(layers []int) {
	m.auxHiddenLayers = append([]int(nil), layers...)
}

// TapLayerInputs makes the taps read the next layer's input; false, the
// default, reads the layer outputs.
func (m *Model) TapLayerInputs(inputs bool) { m.tapLayerInputs = inputs }

// AdaptiveDraftDepth keeps a block draft's fixed depth with its confidence
// cut: every extra verify row reads more experts, so rows the draft itself
// doubts cost more than they return.
func (m *Model) AdaptiveDraftDepth() bool { return false }

// PackedRows declares that Forward accepts packed batches: several requests'
// rows concatenated along the token axis of a single-row InputIDs, one
// SeqOffsets and SeqQueryLens entry per request. Every request-owned part
// (attention, gated-delta recurrence, Engram history, caches) reads its own
// segment, so a shared verification forward costs the sum of the requests'
// rows instead of the widest row times the request count.
func (m *Model) PackedRows() bool { return true }

// TokenEmbeddings is the raw lookup, for a draft that embeds with the
// target's table.
func (m *Model) TokenEmbeddings(ids *mlx.Array) *mlx.Array { return m.EmbedTokens.Forward(ids) }

// RawLogits is the head projection without any output decoration.
func (m *Model) RawLogits(hidden *mlx.Array) *mlx.Array { return m.LMHead.Forward(hidden) }

// DraftHead is a 4-bit copy of the 8-bit head for a block draft: drafting
// reads half the head bytes, and the target's own head still decides every
// committed token. Other heads return nil, and the draft reads the target's
// own head through RawLogits so the head is held once.
func (m *Model) DraftHead() nn.LinearLayer {
	q, ok := m.LMHead.(*nn.QuantizedLinear)
	if !ok || q.Bits != 8 {
		return nil
	}
	w := mlx.Dequantize(q.Weight, q.Scales, q.QBiases, q.GroupSize, q.Bits, q.Mode, q.GlobalScale).AsType(mlx.DTypeBFloat16)
	return nn.NewQuantizedLinear(w, nil, 64, 4, "affine")
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) MaxContextLength() int {
	return int(m.MaxPositionEmbeddings)
}

func (m *Model) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	if m.Vision == nil {
		return nil, fmt.Errorf("this model does not support media input")
	}
	return m.Vision.PrepareMedia(segments)
}

func (m *Model) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	return m.Vision.EncodeMedia(item, data)
}

type Layer struct {
	AttentionConnection *hyperConnection
	MLPConnection       *hyperConnection
	Linear              *linearAttention
	Attention           *fullAttention
	MoE                 *sparseMoE
	PLE                 *PLE

	// Main attention/recurrent caches occupy the first len(Layers) slots.
	// These indices identify this layer's additional state in the same slice.
	indexerCache int
	pleCache     int
}

func (m *Model) loadLayer(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix, kind string, layer int) (*Layer, error) {
	l := &Layer{}
	var err error
	if l.AttentionConnection, err = loadHyperConnection(linears, tensors, prefix+".attn_hyper_connection", true, m.Config); err != nil {
		return nil, err
	}
	if l.MLPConnection, err = loadHyperConnection(linears, tensors, prefix+".mlp_hyper_connection", true, m.Config); err != nil {
		return nil, err
	}
	if kind == "linear_attention" {
		if l.Linear, err = loadLinearAttention(linears, tensors, prefix+".linear_attn"); err != nil {
			return nil, err
		}
	} else if l.Attention, err = loadFullAttention(linears, tensors, prefix+".self_attn", m.RMSNormEps); err != nil {
		return nil, err
	}
	if l.MoE, err = m.loadSparseMoE(linears, tensors, prefix+".mlp"); err != nil {
		return nil, err
	}

	for _, id := range m.PLELayerIDs {
		// PLE layer IDs are one-based and identify the layer receiving the
		// additive n-gram features before its attention branch.
		if int(id-1) == layer {
			l.PLE, err = m.loadPLE(linears, tensors, prefix+".ple")
			if err != nil {
				return nil, err
			}
		}
	}
	return l, nil
}

// Forward returns the layer's output streams and the stream its attention
// connection mixed from x, the input a layer-input tap reads.
func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c, side cache.Layer, rope ropeTables, cfg *Config) (out, input *mlx.Array) {
	input, state := l.AttentionConnection.Prepare(x, cfg)
	branch := input
	if l.Linear != nil {
		branch = l.Linear.Forward(branch, b, c, cfg)
	} else {
		branch = l.Attention.Forward(branch, b, c, side, rope, cfg)
	}
	x, normed := l.AttentionConnection.InjectNorm(state, branch, l.MLPConnection.Norm, cfg)

	branch, state = l.MLPConnection.PrepareNormed(x, normed, cfg)
	branch = l.MoE.Forward(branch, cfg)
	return l.MLPConnection.Inject(state, branch, cfg), input
}
