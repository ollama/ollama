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
	// completed group is dispatched to the GPU. Smaller groups overlap more of
	// the host build; 2 and 4 measured the same, so 4 keeps fewer dispatches.
	forwardDispatchChunk = 4
	// forwardDispatchRows bounds the dispatch-ahead path to decode-sized
	// batches; prefill keeps a single graph.
	forwardDispatchRows = 8
)

// loadTokenizer uses the root tokenizer.json when the manifest has one, as
// every Flash-Next manifest does, and otherwise the compat tokenizer. The root
// tokenizer_config.json names the same special tokens as the compat one.
func loadTokenizer(root *model.Root, configData []byte) (*tokenizer.Tokenizer, error) {
	if _, ok := root.Manifest.ConfigLayer("tokenizer.json"); ok {
		return root.LoadTokenizer(configData)
	}
	data, err := root.Manifest.ReadConfig(compatTokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	config := &tokenizer.TokenizerConfig{ConfigJSON: configData}
	if data, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		config.GenerationConfigJSON = data
	}
	if data, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		config.TokenizerConfigJSON = data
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
	// DraftHead is the MTP draft's cheaper head (draft_head.go), or nil.
	DraftHead nn.LinearLayer
	MTP       *MTPHead
	Vision    *qwen3_5.VisionAdapter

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

	tok, err := loadTokenizer(root, configData)
	if err != nil {
		return nil, err
	}
	group, bits, mode, tensorQuant := root.Quantization()
	hostPLE, err := openHostPLETables(root, &cfg)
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
		}
	}
	if m.MTP, err = m.loadMTP(linears, tensors); err != nil {
		return fmt.Errorf("load MTP: %w", err)
	}
	m.prepareFused()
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

	var features []*mlx.Array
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
			hidden = mlx.Add(hidden, layer.PLE.Forward(hidden, b, tokens, m.Config))
		}
		var c, side cache.Layer
		if len(caches) > 0 {
			c = caches[i]
			if layer.Attention != nil {
				side = caches[layer.indexerCache]
			}
		}
		hidden = layer.Forward(hidden, b, c, side, rope, m.Config)
		if slices.Contains(m.auxHiddenLayers, i) {
			features = append(features, meanStreams(hidden, m.Config))
		}
		if dispatchAhead && (i+1)%forwardDispatchChunk == 0 && i+1 < len(m.Layers) {
			// Dispatch this group now: the next group's host build overlaps the
			// GPU running it, so a decode round's graph build does not leave the
			// GPU idle behind a single monolithic eval.
			mlx.AsyncEval(hidden)
		}
	}
	multiHidden := hidden
	hidden = m.OutputMixer.Reduce(multiHidden, m.Config)
	if len(features) > 0 {
		return hidden, mlx.Concatenate(features, -1)
	}
	return hidden, multiHidden
}

// meanStreams drops the residual streams, the form a block drafter reads its
// tapped target layers in. When taps are set they replace the multi-stream
// hidden the MTP head consumes; only one draft ever loads.
func meanStreams(hidden *mlx.Array, cfg *Config) *mlx.Array {
	dims := hidden.Dims()
	streams := mlx.Reshape(hidden, int32(dims[0]), int32(dims[1]), cfg.HCCount, cfg.HiddenSize)
	return mlx.Mean(streams, 2, false)
}

func (m *Model) Unembed(hidden *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(hidden)
}

// NumLayers is the depth a block drafter's tap ids are validated against.
func (m *Model) NumLayers() int { return len(m.Layers) }

// SetAuxHiddenLayers taps the listed layers' outputs, which Forward then
// returns concatenated as the draft-conditioning features.
func (m *Model) SetAuxHiddenLayers(layers []int) {
	m.auxHiddenLayers = append([]int(nil), layers...)
}

// TokenEmbeddings is the raw lookup, for a draft that embeds with the
// target's table.
func (m *Model) TokenEmbeddings(ids *mlx.Array) *mlx.Array { return m.EmbedTokens.Forward(ids) }

// RawLogits is the head projection without any output decoration.
func (m *Model) RawLogits(hidden *mlx.Array) *mlx.Array { return m.LMHead.Forward(hidden) }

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

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c, side cache.Layer, rope ropeTables, cfg *Config) *mlx.Array {
	branch, state := l.AttentionConnection.Prepare(x, cfg)
	if l.Linear != nil {
		x = l.AttentionConnection.injectProjection(state, l.Linear.Out, l.Linear.forwardGated(branch, b, c, cfg), cfg)
	} else {
		x = l.AttentionConnection.injectProjection(state, l.Attention.OProj, l.Attention.forwardGated(branch, b, c, side, rope, cfg), cfg)
	}

	branch, state = l.MLPConnection.Prepare(x, cfg)
	if out := l.MoE.forwardInject(branch, l.MLPConnection, state, cfg); out != nil {
		return out
	}
	branch = l.MoE.Forward(branch, cfg)
	return l.MLPConnection.Inject(state, branch, cfg)
}
