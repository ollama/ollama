package model

import "slices"

// ConfigV2 represents the configuration metadata for a model.
type ConfigV2 struct {
	ModelFormat   string   `json:"model_format"`
	ModelFamily   string   `json:"model_family"`
	ModelFamilies []string `json:"model_families"`
	ModelType     string   `json:"model_type"` // shown as Parameter Size
	FileType      string   `json:"file_type"`  // shown as Quantization Level
	// GenerationDefaults stores model-authored sampler defaults. These are
	// lower precedence than Modelfile PARAMETERs and request options.
	GenerationDefaults GenerationDefaults `json:"generation_defaults,omitempty"`
	Renderer           string             `json:"renderer,omitempty"`
	Parser             string             `json:"parser,omitempty"`
	Requires           string             `json:"requires,omitempty"`

	RemoteHost  string `json:"remote_host,omitempty"`
	RemoteModel string `json:"remote_model,omitempty"`

	Capabilities []string `json:"capabilities,omitempty"`
	ContextLen   int      `json:"context_length,omitempty"`
	EmbedLen     int      `json:"embedding_length,omitempty"`
	// Voices names the speech voices a model takes that are not stored as
	// voice tensors.
	Voices   []string `json:"voices,omitempty"`
	BaseName string   `json:"base_name,omitempty"`
	Draft    *Draft   `json:"draft,omitempty"`
	// SourceURL and SourceRevision record the upstream release the weights
	// were converted from, such as a Hugging Face repository and commit.
	SourceURL      string `json:"source_url,omitempty"`
	SourceRevision string `json:"source_revision,omitempty"`
}

// AddCapabilities preserves inherited and inferred capabilities.
func (c *ConfigV2) AddCapabilities(capabilities ...string) {
	for _, capability := range capabilities {
		if !slices.Contains(c.Capabilities, capability) {
			c.Capabilities = append(c.Capabilities, capability)
		}
	}
}

// Draft describes an auxiliary draft model stored in the same manifest.
type Draft struct {
	ModelFormat  string `json:"model_format,omitempty"`
	Architecture string `json:"architecture,omitempty"`
	TensorPrefix string `json:"tensor_prefix,omitempty"`
	Config       string `json:"config,omitempty"`
}
