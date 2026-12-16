package server

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func mlxAdapterRequest(t *testing.T, config []byte, projection string) api.CreateRequest {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	base := model.ConfigV2{ModelFormat: manifest.FormatSafetensors, Capabilities: []string{"completion"}}
	createSafetensorsTestModel(t, "base", base, []manifest.Layer{
		{Name: "config.json", MediaType: manifest.MediaTypeImageJSON, Digest: createTestBlob(t, config), Size: int64(len(config))},
	})
	prefix := "base_model.model." + projection + ".lora_"
	weights := createTestSafetensorsBlob(t, []*safetensors.TensorData{
		safetensors.NewTensorDataFromBytes(prefix+"A.weight", "BF16", []int32{2, 4}, make([]byte, 16)),
		safetensors.NewTensorDataFromBytes(prefix+"B.weight", "BF16", []int32{4, 2}, make([]byte, 16)),
	})
	cfg := fmt.Sprintf(`{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":[%q]}`, projection)
	return api.CreateRequest{
		Model: "adapted", From: "base", Stream: &stream,
		Adapters: map[string]string{
			manifest.AdapterConfigName:  createTestBlob(t, []byte(cfg)),
			manifest.AdapterWeightsName: weights,
		},
	}
}

func TestCreateMLXAdapterRejectsUnsupportedBase(t *testing.T) {
	config := []byte(`{
		"architectures": ["Qwen3ForCausalLM"],
		"hidden_size": 4, "num_attention_heads": 1, "num_hidden_layers": 1,
		"intermediate_size": 4, "vocab_size": 8
	}`)
	request := mlxAdapterRequest(t, config, "model.layers.0.self_attn.v_proj")
	var s Server
	w := createRequest(t, s.CreateHandler, request)
	if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "unsupported") {
		t.Fatalf("unsupported base: %d %s", w.Code, w.Body.String())
	}
}

func TestCreateMLXAdapter(t *testing.T) {
	config := []byte(`{
		"architectures": ["Inkling2LoopForConditionalGeneration"],
		"text_config": {
			"hidden_size": 4, "vocab_size": 8, "unpadded_vocab_size": 8, "model_max_length": 128,
			"num_hidden_layers": 1, "n_layers_per_attn_res_block": 1, "attn_res_normalize_values": true,
			"loop_config": {"core_start": 0, "core_end": 1, "num_passes": 2, "gate_rank": 1},
			"num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 4,
			"swa_num_attention_heads": 1, "swa_num_key_value_heads": 1, "swa_head_dim": 4,
			"sconv_kernel_size": 1, "d_rel": 2, "rel_extent": 4, "sliding_window_size": 8,
			"rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 1, "rel_l2_clip_threshold": 1,
			"n_routed_experts": 2, "num_experts_per_tok": 1, "intermediate_size": 4,
			"route_scale": 1, "use_value_norm_no_gamma": true
		}
	}`)
	request := mlxAdapterRequest(t, config, "language_model.layers.0.attn.wv_dv")
	var s Server
	writeManifestListVariant(t, "gguf-child", manifest.FormatGGUF)
	w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: "inkling-list", List: []string{"gguf-child", request.From}, Stream: &stream})
	if w.Code != http.StatusOK {
		t.Fatalf("create list: %d %s", w.Code, w.Body.String())
	}
	request.From = "inkling-list"
	w = createRequest(t, s.CreateHandler, request)
	if w.Code != http.StatusOK {
		t.Fatalf("create: %d %s", w.Code, w.Body.String())
	}
	base, err := GetModelForRunner(request.From, manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	adapted, err := GetModel(request.Model)
	if err != nil {
		t.Fatal(err)
	}
	if adapted.ManifestDigest == base.ManifestDigest || schedulerModelKey(base) != schedulerModelKey(adapted) {
		t.Fatal("expected distinct tags to share the base runner key")
	}
	want := manifest.AdapterRef{
		Config:  request.Adapters[manifest.AdapterConfigName],
		Weights: request.Adapters[manifest.AdapterWeightsName],
	}
	if adapted.Adapter != want || base.Adapter != (manifest.AdapterRef{}) {
		t.Fatalf("base=%+v adapted=%+v", base.Adapter, adapted.Adapter)
	}
	mf, err := manifest.ParseNamedManifest(model.ParseName(request.Model))
	if err != nil {
		t.Fatal(err)
	}
	original, err := manifest.ParseNamedManifestForRunner(model.ParseName(request.From), manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.EqualFunc(mf.TensorLayers(), original.TensorLayers(), func(a, b manifest.Layer) bool { return a.Name == b.Name && a.Digest == b.Digest }) {
		t.Fatalf("unexpected base weights: %v", mf.TensorLayers())
	}

	request.Adapters[manifest.AdapterConfigName] = createTestBlob(t, []byte(`{"peft_type":"LORA","r":3,"lora_alpha":4,"target_modules":["language_model.layers.0.attn.wv_dv"]}`))
	w = createRequest(t, s.CreateHandler, request)
	if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "shape") {
		t.Fatalf("invalid replacement: %d %s", w.Code, w.Body.String())
	}
	after, err := GetModel(request.Model)
	if err != nil {
		t.Fatal(err)
	}
	if after.ManifestDigest != adapted.ManifestDigest {
		t.Fatal("failed create replaced the previous tag")
	}
}
