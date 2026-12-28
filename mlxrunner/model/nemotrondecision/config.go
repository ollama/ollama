package nemotrondecision

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"

	"github.com/ollama/ollama/mlxrunner/model/llama"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type config struct {
	llama.Config
	ModelType     string `json:"model_type"`
	HeadSize      int32  `json:"head_dim"`
	HiddenAct     string `json:"hidden_act"`
	Causal        bool   `json:"is_causal"`
	AttentionBias bool   `json:"attention_bias"`
	MLPBias       bool   `json:"mlp_bias"`
	SlidingWindow int    `json:"sliding_window"`
	Mask          int32  `json:"mask_token_id"`
	StateEnd      int32  `json:"state_end_token_id"`
	Rope          struct {
		nn.RopeParameters
		Beta float32 `json:"llama_4_scaling_beta"`
	} `json:"rope_parameters"`
	decisionConfig `json:"-"`
}

type decisionConfig struct {
	Labels        map[string][]string `json:"labels"`
	Temperature   map[string]float32  `json:"temperature"`
	NoulOptions   []string            `json:"noul_options"`
	Layout        string              `json:"decision_attention_layout"`
	Readout       int32               `json:"readout_token_id"`
	Separator     int32               `json:"state_end_token_id"`
	MaxInput      int                 `json:"max_input_tokens"`
	MaxQuestions  int                 `json:"max_questions"`
	MaxCandidates int                 `json:"max_candidates_per_read"`
}

func (c *config) limit() int { return min(int(c.MaxPositionEmbeddings), c.MaxInput) }

func parseConfig(data, sidecar []byte) (*config, error) {
	var c config
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("Nemotron config.json: %w", err)
	}
	if err := json.Unmarshal(sidecar, &c.decisionConfig); err != nil {
		return nil, fmt.Errorf("Nemotron decision.json: %w", err)
	}
	if c.ModelType != "ministral3" || c.Causal || c.AttentionBias || c.MLPBias ||
		c.SlidingWindow != 0 || c.HiddenAct != "silu" || c.TieWordEmbeddings {
		return nil, fmt.Errorf("unsupported Nemotron decision backbone")
	}
	if c.NumHiddenLayers < 1 || c.NumHiddenLayers > 256 || c.HiddenSize < 1 || c.IntermediateSize < 1 ||
		c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 ||
		c.HeadSize != 128 ||
		int64(c.NumAttentionHeads)*int64(c.HeadSize) != int64(c.HiddenSize) ||
		c.RMSNormEps <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid Nemotron decision dimensions")
	}
	if c.Rope.TypeName() != "yarn" || c.Rope.OriginalMaxPositionEmbeddings <= 0 ||
		c.Rope.RopeTheta <= 1 || c.Rope.Factor <= 0 || c.Rope.Beta <= 0 {
		return nil, fmt.Errorf("invalid Nemotron decision rope_parameters")
	}
	c.Config.HeadDim = c.HeadSize
	c.RopeTheta = c.Rope.RopeTheta
	c.Scale = float32(1 / math.Sqrt(float64(c.HeadDim)))
	if c.Layout != "state_sees_own_question" || c.limit() <= 0 || c.MaxQuestions <= 0 || c.MaxCandidates < 2 ||
		c.Mask != c.Readout || c.StateEnd != c.Separator || c.Mask == c.StateEnd ||
		c.Mask < 0 || c.StateEnd < 0 || max(c.Mask, c.StateEnd) >= c.VocabSize ||
		!slices.Equal(c.NoulOptions, []string{"false", "true"}) {
		return nil, fmt.Errorf("unsupported Nemotron decision layout or readout")
	}
	for _, kind := range []string{"choice", "score", "noul"} {
		labels := c.Labels[kind]
		if c.Temperature[kind] <= 0 || len(labels) < 2 || len(labels) > 256 || (kind == "noul" && len(labels) != 2) {
			return nil, fmt.Errorf("invalid %s temperature or labels", kind)
		}
		seen := make(map[string]bool, len(labels))
		for _, label := range labels {
			if label == "" || seen[label] {
				return nil, fmt.Errorf("invalid %s label %q", kind, label)
			}
			seen[label] = true
		}
	}
	return &c, nil
}

// ContextLength validates both source files before importing weights. The
// decision read limit is smaller than the backbone's positional range.
func ContextLength(data, sidecar []byte) (int, error) {
	c, err := parseConfig(data, sidecar)
	if err != nil {
		return 0, err
	}
	return c.limit(), nil
}
