package ripple_test

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/create"
	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/ripple"
	"github.com/ollama/ollama/mlxrunner/nn"
	modeltypes "github.com/ollama/ollama/types/model"
)

var rippleFloatShapes = map[string][]int{
	"model.embed_tokens.weight": {32, 32}, "lm_head.weight": {32, 32}, "model.norm.weight": {32},
	"model.layers.0.input_layernorm.weight": {32}, "model.layers.0.post_attention_layernorm.weight": {32},
	"model.layers.0.pre_feedforward_layernorm.weight": {32}, "model.layers.0.post_feedforward_layernorm.weight": {32},
	"model.layers.0.self_attn.q_proj.weight": {32, 32}, "model.layers.0.self_attn.k_proj.weight": {16, 32},
	"model.layers.0.self_attn.v_proj.weight": {16, 32}, "model.layers.0.self_attn.o_proj.weight": {32, 32},
	"model.layers.0.self_attn.g_proj.weight": {32, 32}, "model.layers.0.self_attn.q_norm.weight": {16},
	"model.layers.0.self_attn.k_norm.weight": {16}, "model.layers.0.self_attn.value_res_lambda": {1},
}

func rippleFloatBytes(value float32) []byte {
	data := make([]byte, 4)
	binary.LittleEndian.PutUint32(data, math.Float32bits(value))
	return data
}

// Not in create's tests: their binary also starts create's MLX thread, and the
// mlx package caches one default stream per process.
func TestMarkedScalarInputScaleLoadsInRipple(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"architectures":["TestModel"],"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}`), 0o644); err != nil {
			t.Fatal(err)
		}
		var tensors []*safetensors.TensorData
		for name, shape := range rippleFloatShapes {
			size := 1
			shape32 := make([]int32, len(shape))
			for i, dim := range shape {
				size *= dim
				shape32[i] = int32(dim)
			}
			tensors = append(tensors, safetensors.NewTensorDataFromBytes(name, "BF16", shape32, make([]byte, 2*size)))
		}
		for _, projection := range []struct {
			name       string
			rows, cols int
		}{{"gate_proj", 64, 32}, {"up_proj", 64, 32}, {"down_proj", 32, 64}} {
			base := "model.layers.0.mlp." + projection.name
			tensors = append(tensors,
				safetensors.NewTensorDataFromBytes(base+".weight", "U8", []int32{int32(projection.rows), int32(projection.cols / 2)}, make([]byte, projection.rows*projection.cols/2)),
				safetensors.NewTensorDataFromBytes(base+".weight_scale", "F8_E4M3", []int32{int32(projection.rows), int32(projection.cols / 16)}, make([]byte, projection.rows*projection.cols/16)),
				safetensors.NewTensorDataFromBytes(base+".weight_scale_2", "F32", []int32{}, rippleFloatBytes(0.5)),
				safetensors.NewTensorDataFromBytes(base+".input_scale", "F32", []int32{}, rippleFloatBytes(0.25)),
			)
		}
		data, err := io.ReadAll(safetensors.BuildPackedSafetensorsReader(tensors))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), data, 0o644); err != nil {
			t.Fatal(err)
		}
		inv, err := create.ReadInventory(dir)
		if err != nil {
			t.Fatal(err)
		}
		specs, err := create.Plan(inv, create.Classification{Kind: create.SourcePrequantized}, nil)
		if err != nil {
			t.Fatal(err)
		}
		created, err := create.WriteBlobs(context.Background(), specs, dir, create.ManifestBlobStore{})
		if err != nil {
			t.Fatal(err)
		}

		root := &model.Root{Manifest: &manifest.Manifest{}}
		configData, err := json.Marshal(map[string]any{
			"architectures": []string{"RicursiveForCausalLM"}, "hidden_size": 32, "intermediate_size": 64,
			"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
			"vocab_size": 32, "max_position_embeddings": 64, "layer_types": []string{"full_attention"},
			"use_valres": true, "ffn_clamp_threshold": 20,
		})
		if err != nil {
			t.Fatal(err)
		}
		for name, contents := range map[string]string{
			"config.json": string(configData), "tokenizer.json": `{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}`,
		} {
			layer, err := manifest.NewLayer(strings.NewReader(contents), manifest.MediaTypeImageJSON)
			if err != nil {
				t.Fatal(err)
			}
			layer.Name = name
			root.Manifest.Layers = append(root.Manifest.Layers, layer)
		}
		for _, layer := range created {
			root.Manifest.Layers = append(root.Manifest.Layers, manifest.Layer{
				Digest: layer.Digest, Size: layer.Size, MediaType: layer.MediaType, Name: layer.Name,
			})
		}
		config, err := manifest.NewLayer(strings.NewReader(`{"model_format":"safetensors"}`), manifest.MediaTypeImageConfig)
		if err != nil {
			t.Fatal(err)
		}
		const name = "ripple-create-activation-test"
		if err := manifest.WriteManifestWithMetadata(modeltypes.ParseName(name), config, root.Manifest.Layers, manifest.RunnerMLX, manifest.FormatSafetensors); err != nil {
			t.Fatal(err)
		}
		root, err = model.Open(name)
		if err != nil {
			t.Fatal(err)
		}
		loaded, err := model.New(root)
		if err != nil {
			t.Fatal(err)
		}
		weights := make(map[string]*mlx.Array)
		var arrays []*mlx.Array
		for _, layer := range root.Manifest.TensorLayers() {
			path, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				t.Fatal(err)
			}
			for tensorName, array := range mlx.Load(path) {
				if strings.HasSuffix(tensorName, ".scale") {
					tensorName = strings.TrimSuffix(tensorName, ".scale") + "_scale"
				}
				weights[tensorName] = array
				arrays = append(arrays, array)
			}
		}
		mlx.Eval(arrays...)
		if err := loaded.LoadWeights(weights); err != nil {
			t.Fatalf("created artifact failed Ripple load: %v", err)
		}
		ql := loaded.(*ripple.Model).Layers[0].MLP.GateProj.(*nn.QuantizedLinear)
		if (ql.InputScale != nil) != mlx.QQMMAccelerated() {
			t.Fatalf("Ripple InputScale attached = %v, want %v", ql.InputScale != nil, mlx.QQMMAccelerated())
		}
		if ql.InputScale != nil {
			mlx.Eval(ql.InputScale)
			if got := ql.InputScale.Floats(); len(got) != 1 || got[0] != 0.25*mlx.Nvfp4MaxProduct {
				t.Fatalf("Ripple InputScale = %v", got)
			}
		}
	})
}
