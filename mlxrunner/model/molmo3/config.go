package molmo3

import "fmt"

// Config holds the checkpoint's multimodal and text configuration.
type Config struct {
	TextConfig    TextConfig    `json:"text_config"`
	VisionConfig  VisionConfig  `json:"vision_config"`
	AdapterConfig AdapterConfig `json:"adapter_config"`

	ImagePatchID            int32 `json:"image_patch_id"`
	ImageLowResID           int32 `json:"image_low_res_id"`
	ImageColID              int32 `json:"image_col_id"`
	ImageStartTokenID       int32 `json:"image_start_token_id"`
	LowResImageStartTokenID int32 `json:"low_res_image_start_token_id"`
	ImageEndTokenID         int32 `json:"image_end_token_id"`
	FrameStartTokenID       int32 `json:"frame_start_token_id"`
	FrameEndTokenID         int32 `json:"frame_end_token_id"`

	PointPatchID         int32 `json:"point_patch_id"`
	PointSubpatchID      int32 `json:"point_subpatch_id"`
	PointLocID           int32 `json:"point_loc_id"`
	SegMaskID            int32 `json:"seg_mask_id"`
	CenterPatchID        int32 `json:"center_patch_id"`
	CorrespondingPatchID int32 `json:"corresponding_patch_id"`
}

// VisionConfig holds the image encoder configuration.
type VisionConfig struct {
	HiddenSize            int32   `json:"hidden_size"`
	IntermediateSize      int32   `json:"intermediate_size"`
	NumHiddenLayers       int32   `json:"num_hidden_layers"`
	NumAttentionHeads     int32   `json:"num_attention_heads"`
	NumKeyValueHeads      int32   `json:"num_key_value_heads"`
	HeadDim               int32   `json:"head_dim"`
	NumPositionEmbeddings int32   `json:"num_position_embeddings"`
	PatchSize             int32   `json:"patch_size"`
	ImageSize             []int32 `json:"image_size"`
	NumChannels           int32   `json:"num_channels"`
	LayerNormEps          float32 `json:"layer_norm_eps"`
	HiddenAct             string  `json:"hidden_act"`
	AttentionBias         bool    `json:"attention_bias"`
}

// AdapterConfig holds the image pooling and projection configuration.
type AdapterConfig struct {
	VisionFeatureLayer  []int  `json:"vision_feature_layer"`
	NumAttentionHeads   int32  `json:"num_attention_heads"`
	NumKeyValueHeads    int32  `json:"num_key_value_heads"`
	HeadDim             int32  `json:"head_dim"`
	HiddenSize          int32  `json:"hidden_size"`
	IntermediateSize    int32  `json:"intermediate_size"`
	TextHiddenSize      int32  `json:"text_hidden_size"`
	NumPoolingPositions int32  `json:"num_pooling_positions"`
	HiddenAct           string `json:"hidden_act"`
	AttentionBias       bool   `json:"attention_bias"`
	MLPBias             bool   `json:"mlp_bias"`
}

// TextConfig holds the Qwen3-style decoder configuration.
type TextConfig struct {
	HiddenSize            int32   `json:"hidden_size"`
	NumHiddenLayers       int32   `json:"num_hidden_layers"`
	IntermediateSize      int32   `json:"intermediate_size"`
	NumAttentionHeads     int32   `json:"num_attention_heads"`
	NumKeyValueHeads      int32   `json:"num_key_value_heads"`
	HeadDim               int32   `json:"head_dim"`
	VocabSize             int32   `json:"vocab_size"`
	RMSNormEps            float32 `json:"rms_norm_eps"`
	MaxPositionEmbeddings int32   `json:"max_position_embeddings"`
	HiddenAct             string  `json:"hidden_act"`
	QKNormType            string  `json:"qk_norm_type"`
	AttentionBias         bool    `json:"attention_bias"`
	TieWordEmbeddings     bool    `json:"tie_word_embeddings"`
	RopeParameters        struct {
		RopeTheta float32 `json:"rope_theta"`
		RopeType  string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

const additionalVocabSize = 128

func (c *Config) validate() error {
	if err := c.TextConfig.validate(); err != nil {
		return err
	}
	v, a := &c.VisionConfig, &c.AdapterConfig
	if v.HiddenSize == 0 {
		return nil
	}
	if v.IntermediateSize <= 0 || v.NumHiddenLayers <= 0 {
		return fmt.Errorf("invalid vision intermediate_size or num_hidden_layers")
	}
	if v.NumAttentionHeads <= 0 {
		return fmt.Errorf("invalid vision num_attention_heads %d", v.NumAttentionHeads)
	}
	if v.HeadDim <= 0 || v.HiddenSize != v.NumAttentionHeads*v.HeadDim {
		return fmt.Errorf("invalid vision head_dim %d for hidden_size %d", v.HeadDim, v.HiddenSize)
	}
	if v.NumKeyValueHeads != v.NumAttentionHeads {
		return fmt.Errorf("unsupported vision num_key_value_heads %d", v.NumKeyValueHeads)
	}
	if v.HiddenAct != "gelu_pytorch_tanh" {
		return fmt.Errorf("unsupported vision hidden_act %q", v.HiddenAct)
	}
	if !v.AttentionBias {
		return fmt.Errorf("unsupported vision attention_bias false")
	}
	if v.NumChannels != 3 || v.PatchSize <= 0 || len(v.ImageSize) != 2 || v.ImageSize[0] <= 0 || v.ImageSize[1] <= 0 || v.ImageSize[0] != v.ImageSize[1] {
		return fmt.Errorf("invalid vision image_size, patch_size, or num_channels")
	}
	gridSize := v.ImageSize[0] / v.PatchSize
	expectedPositions := gridSize * gridSize
	if v.NumPositionEmbeddings != expectedPositions {
		return fmt.Errorf("invalid vision num_position_embeddings %d, want %d", v.NumPositionEmbeddings, expectedPositions)
	}
	if v.LayerNormEps <= 0 {
		return fmt.Errorf("invalid vision layer_norm_eps %g", v.LayerNormEps)
	}
	if a.NumAttentionHeads <= 0 || a.HeadDim <= 0 || a.HiddenSize != a.NumAttentionHeads*a.HeadDim {
		return fmt.Errorf("invalid adapter num_attention_heads or head_dim")
	}
	if a.NumKeyValueHeads != a.NumAttentionHeads {
		return fmt.Errorf("unsupported adapter num_key_value_heads %d", a.NumKeyValueHeads)
	}
	if a.HiddenAct != "silu" {
		return fmt.Errorf("unsupported adapter hidden_act %q", a.HiddenAct)
	}
	if !a.AttentionBias {
		return fmt.Errorf("unsupported adapter attention_bias false")
	}
	if a.MLPBias {
		return fmt.Errorf("unsupported adapter mlp_bias true")
	}
	if a.IntermediateSize <= 0 || a.TextHiddenSize != c.TextConfig.HiddenSize {
		return fmt.Errorf("invalid adapter intermediate_size or text_hidden_size")
	}
	if a.NumPoolingPositions != 9 {
		return fmt.Errorf("unsupported num_pooling_positions %d", a.NumPoolingPositions)
	}
	if len(a.VisionFeatureLayer) != 2 || a.VisionFeatureLayer[0] != int(v.NumHiddenLayers-1) ||
		a.VisionFeatureLayer[0] <= a.VisionFeatureLayer[1] || a.VisionFeatureLayer[1] < 0 {
		return fmt.Errorf("unsupported vision_feature_layer %v", a.VisionFeatureLayer)
	}
	return nil
}

func (c *TextConfig) baseVocabSize() int32 {
	return c.VocabSize - additionalVocabSize
}

func (c *TextConfig) validate() error {
	if c.NumHiddenLayers <= 0 {
		return fmt.Errorf("invalid num_hidden_layers: %d", c.NumHiddenLayers)
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 {
		return fmt.Errorf("invalid hidden_size or intermediate_size: %d, %d", c.HiddenSize, c.IntermediateSize)
	}
	if c.NumAttentionHeads <= 0 || c.HeadDim <= 0 {
		return fmt.Errorf("invalid num_attention_heads or head_dim: %d, %d", c.NumAttentionHeads, c.HeadDim)
	}
	if c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("invalid num_key_value_heads: %d", c.NumKeyValueHeads)
	}
	if c.VocabSize <= additionalVocabSize {
		return fmt.Errorf("invalid vocab_size: %d", c.VocabSize)
	}
	if c.MaxPositionEmbeddings <= 0 {
		return fmt.Errorf("invalid max_position_embeddings: %d", c.MaxPositionEmbeddings)
	}
	if c.HiddenAct != "silu" {
		return fmt.Errorf("unsupported hidden_act %q", c.HiddenAct)
	}
	if c.QKNormType != "qwen3" {
		return fmt.Errorf("unsupported qk_norm_type %q", c.QKNormType)
	}
	if c.AttentionBias {
		return fmt.Errorf("unsupported attention_bias true")
	}
	if c.TieWordEmbeddings {
		return fmt.Errorf("unsupported tie_word_embeddings true")
	}
	if c.RopeParameters.RopeType != "default" {
		return fmt.Errorf("unsupported rope_type %q", c.RopeParameters.RopeType)
	}
	if c.RopeParameters.RopeTheta <= 0 {
		return fmt.Errorf("invalid rope_theta: %g", c.RopeParameters.RopeTheta)
	}
	return nil
}
