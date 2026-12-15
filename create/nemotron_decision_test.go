package create

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlxrunner"
)

func TestNemotronDecisionImport(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{
        "model_type":"ministral3",
        "num_hidden_layers":34,"hidden_size":4096,
        "num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":14336,"vocab_size":131072,
        "rms_norm_eps":1e-05,"is_causal":false,"head_dim":128,"max_position_embeddings":262144,
        "mask_token_id":100,"state_end_token_id":101,"hidden_act":"silu",
        "rope_parameters":{"rope_type":"yarn","rope_theta":5000000,
        "original_max_position_embeddings":16384,"factor":16,
        "llama_4_scaling_beta":0.1,"mscale":1,"mscale_all_dim":1},
        "architectures":["NemotronForDecision"]
    }`)
	template, err := os.ReadFile("testdata/nemotron_decision_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	for file, data := range map[string][]byte{
		"decision_template.jinja": template,
		"decision.json": []byte(`{
        "decision_attention_layout":"state_sees_own_question","max_input_tokens":131072,
        "max_questions":512,"max_candidates_per_read":1024,
        "readout_token_id":100,"state_end_token_id":101,
        "noul_options":["false","true"],
        "temperature":{"choice":1,"score":1,"noul":1},
        "labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]}
    }`),
	} {
		if err := os.WriteFile(filepath.Join(dir, file), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("lm_head.weight", "BF16", []int32{2, 2}, make([]byte, 8)),
	})
	if !mlxrunner.SupportsArchitecture("NemotronForDecision") {
		t.Error("unregistered decision model")
	}
	names, err := SafetensorsConfigFiles(dir)
	if err != nil || !slices.Contains(names, "decision_template.jinja") {
		t.Errorf("missing template for remote create: %v %v", names, err)
	}
	store := newCaptureStore()
	var info ManifestInfo
	err = Create(t.Context(), "nemotron-test", dir, testPipelineOptions(), store,
		func(_ context.Context, _ string, m ManifestInfo) error { info = m; return nil }, func(string) {})
	if err != nil {
		t.Fatal(err)
	}
	cfg := info.ModelConfig
	if cfg.Renderer != "nemotron-decision" || cfg.Parser != "" || !slices.Equal(cfg.Capabilities, []string{"decision"}) || store.blobs["decision.json"] == nil {
		t.Fatalf("wrong metadata: %+v", cfg)
	}
	var imported struct {
		Limit int `json:"max_position_embeddings"`
	}
	if err := json.Unmarshal(store.blobs["config.json"], &imported); err != nil || imported.Limit != 131072 {
		t.Fatalf("context: %v %v", imported, err)
	}
}

func TestNemotronDecisionRejectsIncompatibleMetadata(t *testing.T) {
	dir := t.TempDir()
	source := sourceModelConfig{Architectures: []string{"NemotronForDecision"}}
	for _, tt := range []struct{ parser, renderer string }{{"qwen3", ""}, {"", "d3"}} {
		if _, err := inferSafetensorsConfig(dir, source, tt.parser, tt.renderer); err == nil {
			t.Errorf("accepted incompatible overrides: %+v", tt)
		}
	}
	for _, file := range []string{"decision.json", "decision_template.jinja"} {
		if err := os.WriteFile(filepath.Join(dir, file), []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := nemotronDecisionConfig(Inventory{Dir: dir, RawConfig: json.RawMessage(`{}`)}); err == nil || !strings.Contains(err.Error(), "decision_template.jinja") {
		t.Fatalf("expected rejection of unknown template, got %v", err)
	}
}
