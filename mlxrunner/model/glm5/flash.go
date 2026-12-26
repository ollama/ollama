package glm5

import (
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

type linearAttentionConfig struct {
	Heads      int     `json:"num_heads"`
	Width      int     `json:"head_dim"`
	Kernel     int     `json:"short_conv_kernel_size"`
	LowerBound float32 `json:"gate_lower_bound"`
}

type flashConfig struct {
	textConfig
	AttentionLayers []string              `json:"layer_types"`
	Linear          linearAttentionConfig `json:"linear_attn_config"`
	PoolSize        int                   `json:"index_kpool"`
	PoolCompress    bool                  `json:"index_kpool_compress"`
	PoolTail        bool                  `json:"index_kpool_always_select_tail"`
	HyperConnected  bool                  `json:"mhc"`
	Streams         int                   `json:"hc_mult"`
	SinkhornSteps   int                   `json:"hc_sinkhorn_iters"`
	MixEps          float32               `json:"hc_eps"`
	Vision          visionConfig          `json:"-"`
	ImageToken      int32                 `json:"-"`
}

func newFlashModel(root *model.Root) (model.Model, error) {
	data, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, err
	}
	var config struct {
		Text       flashConfig  `json:"text_config"`
		Vision     visionConfig `json:"vision_config"`
		ImageToken int32        `json:"image_token_id"`
		ImageStart int32        `json:"image_start_token_id"`
		ImageEnd   int32        `json:"image_end_token_id"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("parse GLM Flash configuration: %w", err)
	}
	cfg := &config.Text
	if err := cfg.textConfig.validate(); err != nil {
		return nil, err
	}
	if len(cfg.AttentionLayers) != cfg.Layers || cfg.Linear.Heads <= 0 || cfg.Linear.Width <= 0 || cfg.Linear.Kernel < 2 || cfg.Linear.LowerBound >= 0 {
		return nil, fmt.Errorf("invalid GLM Flash linear attention configuration")
	}
	if cfg.PoolSize < 2 || cfg.IndexTopK%cfg.PoolSize != 0 || !cfg.PoolCompress || !cfg.PoolTail || cfg.RotaryWidth != 0 {
		return nil, fmt.Errorf("unsupported GLM Flash sparse indexer configuration")
	}
	if !cfg.HyperConnected || cfg.Streams < 2 || cfg.SinkhornSteps <= 0 || cfg.MixEps <= 0 {
		return nil, fmt.Errorf("invalid GLM Flash hyper-connection configuration")
	}
	previousIndexer := false
	for i, kind := range cfg.AttentionLayers {
		switch kind {
		case "linear_attention":
			previousIndexer = false
		case "deepseek_sparse_attention":
			if cfg.IndexLayers[i] == "shared" && !previousIndexer {
				return nil, fmt.Errorf("GLM Flash shared indexer at layer %d has no preceding sparse indexer", i)
			}
			previousIndexer = true
		default:
			return nil, fmt.Errorf("unsupported GLM Flash attention type %q in layer %d", kind, i)
		}
	}
	if err := config.Vision.validate(cfg.HiddenSize, config.ImageToken, cfg.Vocabulary); err != nil {
		return nil, err
	}
	cfg.Vision, cfg.ImageToken = config.Vision, config.ImageToken
	tok, err := root.LoadTokenizer(data)
	if err != nil {
		return nil, err
	}
	if config.ImageStart <= 0 || config.ImageEnd <= 0 || int(config.ImageStart) >= cfg.Vocabulary || int(config.ImageEnd) >= cfg.Vocabulary {
		return nil, fmt.Errorf("invalid GLM Flash image boundary tokens")
	}
	var processor struct {
		Image imageProcessor `json:"image_processor"`
	}
	if err := root.Manifest.ReadConfigJSON("processor_config.json", &processor); err != nil {
		return nil, fmt.Errorf("read GLM Flash processor configuration: %w", err)
	}
	if err := processor.Image.validate(cfg.Vision); err != nil {
		return nil, err
	}
	return &flashModel{
		Model:     &Model{config: cfg.textConfig, flash: cfg, root: root, tok: tok},
		processor: processor.Image, imageStart: config.ImageStart, imageEnd: config.ImageEnd,
	}, nil
}

type hyperConnection struct {
	Projection, Base, Scale *mlx.Array
	streams, steps          int
	normEps, mixEps         float32
}

func loadHyperConnection(w *weights, path string, cfg *flashConfig) *hyperConnection {
	h := &hyperConnection{
		Projection: w.tensor(path + "_fn"), Base: w.tensor(path + "_base"), Scale: w.tensor(path + "_scale"),
		streams: cfg.Streams, steps: cfg.SinkhornSteps, normEps: cfg.Epsilon, mixEps: cfg.MixEps,
	}
	width := (cfg.Streams + 2) * cfg.Streams
	if w.err == nil && (h.Projection.NumDims() != 2 || h.Projection.Dim(0) != width || h.Projection.Dim(1) != cfg.Streams*cfg.HiddenSize || h.Base.Size() != width || h.Scale.Size() != 3) {
		w.err = fmt.Errorf("invalid GLM Flash hyper-connection tensors at %s", path)
	}
	return h
}

type streamMix struct {
	post, residual *mlx.Array
}

func (h *hyperConnection) prepare(x *mlx.Array) (*mlx.Array, streamMix) {
	if h == nil {
		return x, streamMix{}
	}
	flat := x.Reshape(x.Dim(0), x.Dim(1), -1).AsType(mlx.DTypeFloat32)
	variance := mlx.Mean(mlx.Mul(flat, flat), -1, true)
	projected := flat.Matmul(h.Projection.AsType(mlx.DTypeFloat32).Transpose(1, 0))
	pre, post, residual := mlx.ConnectionMix(projected, variance, h.Scale, h.Base, h.streams, h.steps, h.normEps, h.mixEps)
	collapsed := mlx.Mul(mlx.ExpandDims(pre, -1), x).SumAxis(2, false).AsType(x.DType())
	return collapsed, streamMix{post: post, residual: residual}
}

func (s streamMix) add(x, branch *mlx.Array) *mlx.Array {
	if s.post == nil {
		return x.Add(branch)
	}
	mixed := s.residual.AsType(x.DType()).Transpose(0, 1, 3, 2).Matmul(x)
	return mixed.Add(mlx.Mul(mlx.ExpandDims(s.post.AsType(x.DType()), -1), mlx.ExpandDims(branch, -2)))
}

func collapseFlashStreams(x *mlx.Array) *mlx.Array {
	// The checkpoint averages the residual streams before rounding to BF16.
	return mlx.Mean(x.AsType(mlx.DTypeFloat32), 2, false).AsType(x.DType())
}
