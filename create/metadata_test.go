package create

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestDetectSafetensorsCapabilities(t *testing.T) {
	const thinkingTemplate = `{%- if '</think>' in content %}{{ content.split('</think>')[-1] }}{%- endif %}<think>\n</think>`
	tests := []struct {
		name         string
		configJSON   string
		chatTemplate string
		want         modelCapabilities
	}{
		{name: "thinking template", configJSON: `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`, chatTemplate: thinkingTemplate, want: modelCapabilities{thinking: true}},
		{name: "plain qwen3", configJSON: `{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}`, want: modelCapabilities{}},
		{name: "qwen3.5 always thinks", configJSON: `{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe"}`, want: modelCapabilities{thinking: true}},
		{name: "qwen3-next always thinks", configJSON: `{"architectures":["Qwen3NextForCausalLM"]}`, want: modelCapabilities{thinking: true}},
		{name: "qwen4 always thinks", configJSON: `{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp"}`, want: modelCapabilities{thinking: true}},
		{name: "qwen4 moe always thinks", configJSON: `{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}`, want: modelCapabilities{thinking: true}},
		{name: "vision config", configJSON: `{"architectures":["Gemma4ForConditionalGeneration"],"vision_config":{}}`, want: modelCapabilities{vision: true}},
		{name: "flat vision flag", configJSON: `{"architectures":["MuseGlimmerForConditionalGeneration"],"has_vision":true}`, want: modelCapabilities{vision: true}},
		{name: "audio config", configJSON: `{"architectures":["Qwen3OmniForConditionalGeneration"],"audio_config":{}}`, want: modelCapabilities{audio: true}},
		{name: "plain llama", configJSON: `{"architectures":["LlamaForCausalLM"],"model_type":"llama"}`, want: modelCapabilities{}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg sourceModelConfig
			if err := json.Unmarshal([]byte(tt.configJSON), &cfg); err != nil {
				t.Fatal(err)
			}
			if got := detectCapabilitiesFromConfig(cfg, tt.chatTemplate); got != tt.want {
				t.Fatalf("detectCapabilitiesFromConfig() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestMolmo3Metadata(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"architectures":["Molmo3ForConditionalGeneration"],"model_type":"molmo3","vision_config":{}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	got := inferConfigForTest(t, dir, "", "")
	if got.Parser != "" || got.Renderer != "molmo3" {
		t.Fatalf("parser/renderer = %q/%q, want empty/molmo3", got.Parser, got.Renderer)
	}
	if want := []string{"completion", "vision"}; !slices.Equal(got.Capabilities, want) {
		t.Fatalf("capabilities = %v, want %v", got.Capabilities, want)
	}
}

func TestInferSafetensorsConfigAppliesOverrides(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"architectures":["Qwen3ForCausalLM"]}`), 0o644); err != nil {
		t.Fatal(err)
	}

	config := inferConfigForTest(t, dir, "functiongemma", "custom-renderer")
	if config.ModelFormat != "safetensors" {
		t.Fatalf("model format = %q, want safetensors", config.ModelFormat)
	}
	if config.Parser != "functiongemma" || config.Renderer != "custom-renderer" {
		t.Fatalf("parser/renderer = %q/%q, want overrides", config.Parser, config.Renderer)
	}
	if want := []string{"completion", "tools"}; !slices.Equal(config.Capabilities, want) {
		t.Fatalf("capabilities = %v, want %v", config.Capabilities, want)
	}
}

func TestGemma4RendererFromTemplate(t *testing.T) {
	for _, tc := range []struct{ template, override, want string }{
		{"nemotron", "", "gemma4-nemotron"},
		{"nemotron", "gemma4-small", "gemma4-small"},
		{"e2b", "", "gemma4"},
		{"31b", "", "gemma4"},
	} {
		dir := t.TempDir()
		writeConfigJSON(t, dir, `{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4"}`)
		data, err := os.ReadFile("../model/renderers/testdata/gemma4_" + tc.template + "_chat_template.jinja2")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), data, 0o600); err != nil {
			t.Fatal(err)
		}
		got := inferConfigForTest(t, dir, "", tc.override)
		if got.Renderer != tc.want || got.Parser != "gemma4" {
			t.Errorf("%s (override %q): got %s/%s, want %s/gemma4", tc.template, tc.override, got.Renderer, got.Parser, tc.want)
		}
	}
}

func TestInferSafetensorsConfigIncludesGenerationDefaults(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"architectures":["Qwen3ForCausalLM"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "generation_config.json"), []byte(`{
		"temperature": 0,
		"top_k": 12,
		"top_p": 0.7,
		"min_p": 0.05,
		"repetition_penalty": 1.2,
		"penalty_last_n": -1
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	config := inferConfigForTest(t, dir, "", "")
	for key, want := range map[string]any{
		"temperature":    float64(0),
		"top_k":          int64(12),
		"top_p":          float64(0.7),
		"min_p":          float64(0.05),
		"repeat_penalty": float64(1.2),
		"repeat_last_n":  int64(-1),
	} {
		if got := config.GenerationDefaults[key]; got != want {
			t.Errorf("generation default %s = %#v, want %#v", key, got, want)
		}
	}
}

func TestInferSafetensorsConfigFamilies(t *testing.T) {
	tests := []struct {
		name            string
		config          string
		chatTemplate    string
		standalone      bool
		decisionSidecar bool
		wantParser      string
		wantRenderer    string
		wantCaps        []string
	}{
		{
			name:         "ripple architecture",
			config:       `{"architectures":["RicursiveForCausalLM"],"model_type":"ricursive"}`,
			chatTemplate: `{% for message in messages %}{{ message.content }}{% endfor %}`,
			wantParser:   "ripple",
			wantRenderer: "ripple",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "ripple model type",
			config:       `{"model_type":"ricursive"}`,
			chatTemplate: `<think>{{ reasoning_content }}</think>{{ content }}`,
			standalone:   true,
			wantParser:   "ripple",
			wantRenderer: "ripple",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "qwen3",
			config:       `{"architectures":["Qwen3ForCausalLM"]}`,
			wantParser:   "qwen3",
			wantRenderer: "qwen3-coder",
		},
		{
			name:         "lfm3 text architecture",
			config:       `{"architectures":["Lfm3ForCausalLM"],"model_type":"lfm3"}`,
			wantParser:   "lfm3",
			wantRenderer: "lfm3",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "lfm3 vision architecture",
			config:       `{"architectures":["Lfm3VlForConditionalGeneration"],"model_type":"lfm3_vl","vision_config":{}}`,
			wantParser:   "lfm3",
			wantRenderer: "lfm3",
			wantCaps:     []string{"completion", "vision", "tools", "thinking"},
		},
		{
			name:         "lfm3 omni architecture",
			config:       `{"architectures":["Lfm3OmniForConditionalGeneration"],"model_type":"lfm3_omni","vision_config":{}}`,
			wantParser:   "lfm3-omni",
			wantRenderer: "lfm3-omni",
			wantCaps:     []string{"completion", "vision", "tools", "audio", "speech"},
		},
		{
			name:         "lfm3 audio architecture",
			config:       `{"architectures":["Lfm3AudioForConditionalGeneration"],"model_type":"lfm3_audio"}`,
			wantParser:   "lfm3-audio",
			wantRenderer: "lfm3-audio",
			wantCaps:     []string{"completion", "tools", "audio", "speech"},
		},
		{
			name:         "lfm3 model type fallback",
			config:       `{"model_type":"lfm3"}`,
			wantParser:   "lfm3",
			wantRenderer: "lfm3",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "qwen3.5 text",
			config:       `{"architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3"}`,
			wantParser:   "qwen3.5",
			wantRenderer: "qwen3.5",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "qwen3.5 vision",
			config:       `{"architectures":["Qwen3_5ForConditionalGeneration"],"vision_config":{}}`,
			wantParser:   "qwen3.5",
			wantRenderer: "qwen3.5",
			wantCaps:     []string{"completion", "vision", "tools", "thinking"},
		},
		{
			name:            "pplx decision text",
			config:          `{"architectures":["Qwen3_5Model"]}`,
			decisionSidecar: true,
			wantRenderer:    "pplx",
			wantCaps:        []string{"decision"},
		},
		{
			name:            "pplx decision vision",
			config:          `{"architectures":["Qwen3_5Model"],"vision_config":{}}`,
			decisionSidecar: true,
			wantRenderer:    "pplx",
			wantCaps:        []string{"decision", "vision"},
		},
		{
			name:         "qwen3.8 embedded template",
			config:       `{"architectures":["Qwen3_5ForConditionalGeneration"]}`,
			chatTemplate: `{% set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}{% if preserve_thinking %}{% endif %}`,
			wantParser:   "qwen3.5",
			wantRenderer: "qwen3.8",
		},
		{
			name:         "qwen3.8 standalone template",
			config:       `{"architectures":["Qwen3_5ForConditionalGeneration"]}`,
			chatTemplate: `{% set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}{% if preserve_thinking %}{% endif %}`,
			standalone:   true,
			wantParser:   "qwen3.5",
			wantRenderer: "qwen3.8",
		},
		{
			name:         "qwen4",
			config:       `{"architectures":["Qwen4ExpForConditionalGeneration"],"model_type":"qwen4_exp"}`,
			wantParser:   "qwen3.5",
			wantRenderer: "qwen3.8",
		},
		{
			name:         "qwen4 moe",
			config:       `{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}`,
			wantParser:   "qwen4",
			wantRenderer: "qwen4",
		},
		{
			name:         "gemma4 vision and audio",
			config:       `{"architectures":["Gemma4ForConditionalGeneration"],"vision_config":{},"audio_config":{}}`,
			wantParser:   "gemma4",
			wantRenderer: "gemma4",
			wantCaps:     []string{"completion", "vision", "audio", "tools", "thinking"},
		},
		{
			name:         "glimmer vision",
			config:       `{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","has_vision":true}`,
			wantParser:   "glimmer",
			wantRenderer: "glimmer",
			wantCaps:     []string{"completion", "vision", "tools", "thinking"},
		},
		{
			name:         "glimmer 1.5 standalone template",
			config:       `{"architectures":["MuseGlimmerForConditionalGeneration"],"vision_config":{}}`,
			chatTemplate: `{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}`,
			standalone:   true,
			wantParser:   "glimmer",
			wantRenderer: "glimmer-1.5",
			wantCaps:     []string{"completion", "vision", "tools", "thinking"},
		},
		{
			name:         "laguna",
			config:       `{"architectures":["LagunaForCausalLM"],"model_type":"laguna"}`,
			wantParser:   "laguna",
			wantRenderer: "laguna",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:         "laguna poolside template",
			config:       `{"architectures":["LagunaForCausalLM"],"model_type":"laguna"}`,
			chatTemplate: `{#- Iteration on laguna_glm_thinking_v8/chat_template.jinja -#}`,
			standalone:   true,
			wantParser:   "poolside-v1",
			wantRenderer: "poolside-v1",
		},
		{
			name:         "nemotron text",
			config:       `{"architectures":["NemotronHForCausalLM"],"model_type":"nemotron_h"}`,
			wantParser:   "nemotron-3-nano",
			wantRenderer: "nemotron-3-nano",
		},
		{
			name:         "nemotron fine-tune with own template",
			config:       `{"architectures":["NemotronHForCausalLM"],"model_type":"nemotron_h"}`,
			chatTemplate: "{%- if tools %}<|im_start|>system{%- endif %}",
			standalone:   true,
			wantParser:   "",
			wantRenderer: "",
		},
		{
			name:         "nemotron 3.5 template",
			config:       `{"architectures":["NemotronHForCausalLM"],"model_type":"nemotron_h"}`,
			chatTemplate: "{reasoning effort: efficient}",
			standalone:   true,
			wantParser:   "nemotron-3-nano",
			wantRenderer: "nemotron-3.5-nano",
		},
		{
			name:         "nemotron omni nested config",
			config:       `{"architectures":["NemotronH_Nano_Omni_Reasoning_V3"],"vision_config":{},"sound_config":{},"llm_config":{"model_type":"nemotron_h"}}`,
			wantParser:   "nemotron-3-nano",
			wantRenderer: "nemotron-3-nano",
			wantCaps:     []string{"completion", "vision", "audio", "tools", "thinking"},
		},
		{
			name:         "nemotron super published architecture",
			config:       `{"architectures":["NemotronH_Omni_Reasoning_V3"],"model_type":"nemotron_h_omni","vision_config":{},"sound_config":null,"llm_config":{"model_type":"nemotron_h"}}`,
			wantParser:   "nemotron-3-nano",
			wantRenderer: "nemotron-3.5-super",
			wantCaps:     []string{"completion", "vision", "tools", "thinking"},
		},
		{
			name:         "deepseek",
			config:       `{"architectures":["DeepseekV3ForCausalLM"]}`,
			wantParser:   "deepseek3",
			wantRenderer: "deepseek3",
		},
		{
			name:         "glm4",
			config:       `{"architectures":["GLM4ForCausalLM"]}`,
			wantParser:   "glm-4.7",
			wantRenderer: "glm-4.7",
		},
		{
			name:   "llama",
			config: `{"architectures":["LlamaForCausalLM"]}`,
		},
		{
			name:         "flint",
			config:       `{"architectures":["FlintForCausalLM"],"model_type":"flint"}`,
			wantParser:   "flint",
			wantRenderer: "flint",
			wantCaps:     []string{"completion", "tools", "thinking"},
		},
		{
			name:     "phonon",
			config:   `{"architectures":["GradiumPhononTTSForConditionalGeneration"],"model_type":"gradium_phonon_tts"}`,
			wantCaps: []string{"speech"},
		},
		{
			name:         "nested llm config",
			config:       `{"model_type":"nemotron_h_omni","llm_config":{"model_type":"nemotron_h"}}`,
			wantParser:   "nemotron-3-nano",
			wantRenderer: "nemotron-3-nano",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			configData := []byte(tt.config)
			if err := os.WriteFile(filepath.Join(dir, "config.json"), configData, 0o600); err != nil {
				t.Fatal(err)
			}
			if tt.decisionSidecar {
				if err := os.WriteFile(filepath.Join(dir, "decision_config.json"), []byte(`{}`), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			if tt.chatTemplate != "" {
				name := "tokenizer_config.json"
				data, err := json.Marshal(map[string]string{"chat_template": tt.chatTemplate})
				if tt.standalone {
					name = "chat_template.jinja"
					data = []byte(tt.chatTemplate)
				}
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
					t.Fatal(err)
				}
			}

			config := inferConfigForTest(t, dir, "", "")
			if config.Parser != tt.wantParser || config.Renderer != tt.wantRenderer {
				t.Errorf("parser/renderer = %q/%q, want %q/%q", config.Parser, config.Renderer, tt.wantParser, tt.wantRenderer)
			}
			if tt.wantCaps != nil && !slices.Equal(config.Capabilities, tt.wantCaps) {
				t.Errorf("capabilities = %v, want %v", config.Capabilities, tt.wantCaps)
			}
		})
	}
}

func TestInferSafetensorsCapabilitiesFromParser(t *testing.T) {
	for _, tt := range []struct {
		parser string
		want   []string
	}{
		{parser: "laguna", want: []string{"completion", "tools", "thinking"}},
		{parser: "poolside-v1", want: []string{"completion", "tools", "thinking"}},
		{parser: "functiongemma", want: []string{"completion", "tools"}},
		{parser: "glimmer", want: []string{"completion", "tools", "thinking"}},
		{parser: "deepseek-v41", want: []string{"completion", "tools", "thinking"}},
	} {
		t.Run(tt.parser, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{}`), 0o600); err != nil {
				t.Fatal(err)
			}
			config := inferConfigForTest(t, dir, tt.parser, "")
			if !slices.Equal(config.Capabilities, tt.want) {
				t.Errorf("capabilities = %v, want %v", config.Capabilities, tt.want)
			}
		})
	}
}

func inferConfigForTest(t *testing.T, modelDir, parser, renderer string) model.ConfigV2 {
	t.Helper()
	cfg, _, err := readSourceModelConfig(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	config, err := inferSafetensorsConfig(modelDir, cfg, parser, renderer)
	if err != nil {
		t.Fatal(err)
	}
	return config
}

func TestStrandsDecisionMetadata(t *testing.T) {
	cfg := sourceModelConfig{Architectures: []string{"StrandsDeciderForDecision"}, ModelType: "qwen3_5"}
	// The Qwen backbone must not advertise chat or thinking for a pointer head.
	got, err := inferSafetensorsConfig(t.TempDir(), cfg, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if got.Parser != "" || got.Renderer != "strands" || len(got.Capabilities) != 1 || got.Capabilities[0] != "decision" {
		t.Fatalf("unexpected Strands metadata: %+v", got)
	}
}

func TestD1DecisionMetadata(t *testing.T) {
	for _, tc := range []struct {
		modelType string
		want      []string
	}{
		{"lfm3_vl", []string{"decision", "vision"}},
		{"lfm3_omni", []string{"decision", "vision", "audio"}},
	} {
		cfg := sourceModelConfig{Architectures: []string{"D1Model"}, ModelType: tc.modelType}
		got, err := inferSafetensorsConfig(t.TempDir(), cfg, "", "")
		if err != nil {
			t.Fatal(err)
		}
		if got.Parser != "" || got.Renderer != "d1" || !slices.Equal(got.Capabilities, tc.want) {
			t.Fatalf("%s: unexpected d1 metadata: %+v", tc.modelType, got)
		}
	}
}
