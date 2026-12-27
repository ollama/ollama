// Package glm5 implements the GLM 5 DeepSeek sparse-attention architecture.
package glm5

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

func init() {
	model.Register("GlmMoeDsaForCausalLM", newModel)
	model.Register("Glm5NextForConditionalGeneration", newFlashModel)
}

type textConfig struct {
	HiddenSize        int      `json:"hidden_size"`
	Vocabulary        int      `json:"vocab_size"`
	Layers            int      `json:"num_hidden_layers"`
	Heads             int      `json:"num_attention_heads"`
	KVHeads           int      `json:"num_key_value_heads"`
	Context           int      `json:"max_position_embeddings"`
	Epsilon           float32  `json:"rms_norm_eps"`
	QueryRank         int      `json:"q_lora_rank"`
	KVRank            int      `json:"kv_lora_rank"`
	ContentWidth      int      `json:"qk_nope_head_dim"`
	RotaryWidth       int      `json:"qk_rope_head_dim"`
	ValueWidth        int      `json:"v_head_dim"`
	RotaryInterleave  bool     `json:"rope_interleave"`
	IndexerInterleave bool     `json:"indexer_rope_interleave"`
	IndexHeads        int      `json:"index_n_heads"`
	IndexWidth        int      `json:"index_head_dim"`
	IndexTopK         int      `json:"index_topk"`
	IndexLayers       []string `json:"indexer_types"`
	MLPLayers         []string `json:"mlp_layer_types"`
	DenseLayers       int      `json:"first_k_dense_replace"`
	Experts           int      `json:"n_routed_experts"`
	ExpertGroups      int      `json:"n_group"`
	ExpertsPerToken   int      `json:"num_experts_per_tok"`
	NormalizeRoutes   bool     `json:"norm_topk_prob"`
	RouteScale        float32  `json:"routed_scaling_factor"`
	SwigluLimit       float32  `json:"swiglu_limit"`
	Rope              struct {
		Type  string  `json:"rope_type"`
		Theta float32 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

func (c *textConfig) validate() error {
	if c.Layers <= 0 || c.HiddenSize <= 0 || c.Vocabulary <= 0 || c.Context <= 0 || c.Epsilon <= 0 {
		return fmt.Errorf("invalid GLM decoder dimensions or normalization epsilon")
	}
	if c.Heads <= 0 || c.KVHeads != c.Heads || c.QueryRank <= 0 || c.KVRank <= 0 || c.ContentWidth <= 0 || c.ValueWidth <= 0 {
		return fmt.Errorf("unsupported GLM MLA geometry")
	}
	if c.IndexHeads <= 0 || c.IndexWidth <= 0 || c.IndexTopK <= 0 || c.RotaryWidth < 0 || c.RotaryWidth%2 != 0 || c.RotaryWidth > c.IndexWidth {
		return fmt.Errorf("invalid GLM sparse indexer geometry")
	}
	if c.RotaryWidth > 0 && (c.Rope.Theta <= 0 || c.Rope.Type != "default") {
		return fmt.Errorf("unsupported GLM RoPE parameters")
	}
	if c.ExpertGroups != 1 || c.ExpertsPerToken <= 0 || c.ExpertsPerToken > c.Experts || c.RouteScale <= 0 {
		return fmt.Errorf("unsupported GLM expert routing")
	}
	if len(c.IndexLayers) != c.Layers || c.IndexLayers[0] != "full" {
		return fmt.Errorf("GLM indexer layout must describe all layers and start with a full indexer")
	}
	for i, kind := range c.IndexLayers {
		if kind != "full" && kind != "shared" {
			return fmt.Errorf("unsupported GLM indexer type %q in layer %d", kind, i)
		}
	}
	if len(c.MLPLayers) == 0 && (c.DenseLayers < 0 || c.DenseLayers > c.Layers) || len(c.MLPLayers) != 0 && len(c.MLPLayers) != c.Layers {
		return fmt.Errorf("invalid GLM MLP layout")
	}
	for i, kind := range c.MLPLayers {
		if kind != "dense" && kind != "sparse" {
			return fmt.Errorf("unsupported GLM MLP type %q in layer %d", kind, i)
		}
	}
	return nil
}

func (c *textConfig) sparseMLP(i int) bool {
	if len(c.MLPLayers) != 0 {
		return c.MLPLayers[i] == "sparse"
	}
	return i >= c.DenseLayers
}

type feedForward interface {
	forward(*mlx.Array) *mlx.Array
}

type decoderLayer struct {
	Attention            *sparseAttention
	LinearAttention      *kimiDeltaAttention
	AttentionMix, FFNMix *hyperConnection
	InputNorm            *nn.RMSNorm
	PostNorm             *nn.RMSNorm
	FFN                  feedForward
}

type Model struct {
	Embedding nn.EmbeddingLayer
	Layers    []decoderLayer
	Norm      *nn.RMSNorm
	Head      nn.LinearLayer
	Vision    *visionTower

	config textConfig
	flash  *flashConfig
	root   *model.Root
	tok    *tokenizer.Tokenizer
}

func parseFullConfig(data []byte) (textConfig, error) {
	var cfg textConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return textConfig{}, fmt.Errorf("parse GLM configuration: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return textConfig{}, err
	}
	return cfg, nil
}

// ValidateConfig checks whether the GLM 5.3 Full runner supports the source config.
func ValidateConfig(data []byte) error {
	_, err := parseFullConfig(data)
	return err
}

func newModel(root *model.Root) (model.Model, error) {
	data, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, err
	}
	cfg, err := parseFullConfig(data)
	if err != nil {
		return nil, err
	}
	tok, err := root.LoadTokenizer(data)
	if err != nil {
		return nil, err
	}
	return &Model{config: cfg, root: root, tok: tok}, nil
}

type weights struct {
	tensors map[string]*mlx.Array
	linears model.LinearFactory
	err     error
}

func (w *weights) tensor(name string) *mlx.Array {
	a := w.tensors[name]
	if a == nil && w.err == nil {
		w.err = fmt.Errorf("missing GLM tensor %s", name)
	}
	return a
}

func (w *weights) linear(path string) nn.LinearLayer {
	w.tensor(path + ".weight")
	return w.linears.Make(path)
}

func (w *weights) norm(path string, eps float32) *nn.RMSNorm {
	return nn.NewRMSNorm(w.tensor(path+".weight"), eps)
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	group, bits, mode, quant := m.root.Quantization()
	w := weights{tensors: tensors, linears: model.NewLinearFactory(tensors, group, bits, mode, quant)}
	cfg := &m.config
	prefix := "model"
	pool := 1
	if m.flash != nil {
		prefix = "model.language_model"
		pool = m.flash.PoolSize
		m.Vision = loadVision(&w, &m.flash.Vision)
	}
	w.tensor(prefix + ".embed_tokens.weight")
	m.Embedding = model.MakeEmbeddingLayer(tensors, prefix+".embed_tokens", group, bits, mode, quant)
	m.Head = w.linear("lm_head")
	m.Norm = w.norm(prefix+".norm", cfg.Epsilon)
	m.Layers = make([]decoderLayer, cfg.Layers)
	for i := range m.Layers {
		path := fmt.Sprintf("%s.layers.%d", prefix, i)
		layer := &m.Layers[i]
		if m.flash != nil && m.flash.AttentionLayers[i] == "linear_attention" {
			layer.LinearAttention = loadKimiDeltaAttention(&w, path+".self_attn", m.flash)
		} else {
			layer.Attention = loadSparseAttention(&w, path+".self_attn", cfg, i, pool)
		}
		if m.flash != nil {
			layer.AttentionMix = loadHyperConnection(&w, path+".hc_attn", m.flash)
			layer.FFNMix = loadHyperConnection(&w, path+".hc_ffn", m.flash)
		}
		layer.InputNorm = w.norm(path+".input_layernorm", cfg.Epsilon)
		layer.PostNorm = w.norm(path+".post_attention_layernorm", cfg.Epsilon)
		if cfg.sparseMLP(i) {
			layer.FFN = loadMoE(&w, path+".mlp", cfg, group, bits, mode, quant)
		} else {
			layer.FFN = loadMLP(&w, path+".mlp", cfg.SwigluLimit)
		}
		if w.err != nil {
			return w.err
		}
	}
	m.root = nil
	return w.err
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	x := m.Embedding.Forward(b.InputIDs)
	if m.flash != nil {
		x = m.insertImageFeatures(x, b)
		x = mlx.BroadcastTo(mlx.ExpandDims(x, 2), int32(x.Dim(0)), int32(x.Dim(1)), int32(m.flash.Streams), int32(x.Dim(2)))
	}
	positions := mlx.FromValues(b.SeqOffsets, len(b.SeqOffsets))
	var selection []attentionSelection
	forward := func(current *batch.Batch, start, end int) {
		for i := start; i < end; i++ {
			var state cache.Layer
			if len(caches) != 0 {
				state = caches[i]
			}
			x, selection = m.Layers[i].forward(x, current, state, positions, &m.config, selection)
		}
	}
	if b.InputIDs.Dim(1) <= 128 {
		forward(b, 0, len(m.Layers))
	} else {
		// Long prefill creates large expert intermediates across dozens of
		// layers. Evaluate groups of layers to bound the live working set.
		const layersPerGroup = 4
		for start := 0; start < len(m.Layers); start += layersPerGroup {
			end := min(start+layersPerGroup, len(m.Layers))
			outputs := mlx.ScopedArrays(func() []*mlx.Array {
				// Memoized row views and masks belong to this group's scope.
				current := *b
				current.Memo = batch.Memo{}
				forward(&current, start, end)
				outputs := []*mlx.Array{x}
				for _, picked := range selection {
					outputs = append(outputs, picked.mask, picked.keyIndices)
				}
				return outputs
			})
			if len(caches) != 0 {
				for _, state := range caches[start:end] {
					if state != nil {
						outputs = append(outputs, state.State()...)
					}
				}
			}
			mlx.Eval(outputs...)
		}
	}
	if m.flash != nil {
		x = collapseFlashStreams(x)
	}
	x = m.Norm.Forward(x, 0)
	return x, x
}

func (l *decoderLayer) forward(x *mlx.Array, b *batch.Batch, state cache.Layer, positions *mlx.Array, cfg *textConfig, selection []attentionSelection) (*mlx.Array, []attentionSelection) {
	attnInput, attnMix := l.AttentionMix.prepare(x)
	attnInput = l.InputNorm.Forward(attnInput, 0)
	var attended *mlx.Array
	if l.LinearAttention != nil {
		history, _ := state.(cache.Recurrent)
		attended = l.LinearAttention.forward(attnInput, b, history)
	} else {
		history, _ := state.(cache.Attention)
		attended, selection = l.Attention.forward(attnInput, b, history, positions, cfg, selection)
	}
	x = attnMix.add(x, attended)
	ffnInput, ffnMix := l.FFNMix.prepare(x)
	return ffnMix.add(x, l.FFN.forward(l.PostNorm.Forward(ffnInput, 0))), selection
}

func (m *Model) NewCaches() []cache.Cache {
	caches := make([]cache.Cache, m.config.Layers)
	for i := range caches {
		if m.flash != nil && m.flash.AttentionLayers[i] == "linear_attention" {
			g := m.flash.Linear
			caches[i] = cache.NewRecurrentCache(int32(g.Kernel-1), int32(3*g.Heads*g.Width), int32(g.Heads), int32(g.Width), int32(g.Width))
		} else {
			caches[i] = cache.NewKVCache()
		}
	}
	return caches
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array { return m.Head.Forward(x) }
func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *Model) MaxContextLength() int           { return m.config.Context }

func attentionScale(width int) float32 {
	return float32(1 / math.Sqrt(float64(width)))
}
