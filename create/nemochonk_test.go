package create

import (
	"cmp"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

func nemoBF16(name string, shape ...int32) *st.TensorData {
	n := int32(1)
	for _, d := range shape {
		n *= d
	}
	return st.NewTensorDataFromBytes(name, "BF16", shape, make([]byte, 2*n))
}

// writeNemoChonkSource writes a Mistral-native source directory: params.json
// and one consolidated shard holding a dense tensor, an FP8 block scale,
// an MTP tensor and two packed MXFP4 experts.
func writeNemoChonkSource(t *testing.T, experts int) string {
	t.Helper()
	dir := t.TempDir()
	params := map[string]any{
		"dim": 64, "hybrid_layer_pattern": "M-ME", "gdp": map[string]any{"n_qk_heads": 2},
		"moe": map[string]any{"num_experts": experts}, "mtp": map[string]any{"n_layers": 1, "is_moe": true},
	}
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "params.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tekken.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatal(err)
	}
	u8 := func(name string, rows, cols int32, fill byte) *st.TensorData {
		raw := make([]byte, rows*cols)
		for i := range raw {
			raw[i] = fill + byte(i)
		}
		return st.NewTensorDataFromBytes(name, "U8", []int32{rows, cols}, raw)
	}
	tensors := []*st.TensorData{
		nemoBF16("layers.1.ffn.ffn.w1.weight", 4, 64),
		st.NewTensorDataFromBytes("layers.1.ffn.ffn.w1.qscale_weight", "F32", []int32{4, 2}, encodeFloat32s(1, 1, 1, 1, 1, 1, 1, 1)),
		nemoBF16("mtp_norm.weight", 64),
	}
	for e := range experts {
		for _, root := range []string{"layers.2", "mtp_layers.0"} {
			prefix := root + ".experts." + string(rune('0'+e))
			tensors = append(tensors,
				u8(prefix+".w1.weight", 32, 16, byte(e)),
				u8(prefix+".w1.weight_scale", 32, 1, 127),
				u8(prefix+".w2.weight", 32, 16, byte(e)),
				u8(prefix+".w2.weight_scale", 32, 1, 126),
			)
		}
	}
	createTestSafetensors(t, filepath.Join(dir, "consolidated.safetensors"), tensors)
	return dir
}

func TestNemoChonkImportVisionCapability(t *testing.T) {
	const text = `{"dim":8,"vocab_size":128,"hybrid_layer_pattern":"M","gdp":{"n_qk_heads":2}}`
	const vision = `{
		"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_channels":3,
		"patch_size":14,"spatial_merge_size":2,"max_image_size":1540,"rope_theta":10000,
		"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,
		"mm_projector_id":"patch_merge","add_pre_mm_projector_layer_norm":true
	}`
	const layer = "vision_encoder.transformer.layers.0."
	weights := []*st.TensorData{
		nemoBF16("vision_encoder.patch_conv.weight", 8, 3, 14, 14),
		nemoBF16("vision_encoder.ln_pre.weight", 8),
		nemoBF16("pre_mm_projector_norm.weight", 8),
		nemoBF16("patch_merger.merging_layer.weight", 8, 32),
		nemoBF16("vision_language_adapter.w_in.weight", 8, 8),
		nemoBF16("vision_language_adapter.w_out.weight", 8, 8),
		nemoBF16(layer+"attention_norm.weight", 8),
		nemoBF16(layer+"ffn_norm.weight", 8),
		nemoBF16(layer+"attention.wq.weight", 8, 8),
		nemoBF16(layer+"attention.wk.weight", 8, 8),
		nemoBF16(layer+"attention.wv.weight", 8, 8),
		nemoBF16(layer+"attention.wo.weight", 8, 8),
		nemoBF16(layer+"feed_forward.w1.weight", 16, 8),
		nemoBF16(layer+"feed_forward.w2.weight", 8, 16),
		nemoBF16(layer+"feed_forward.w3.weight", 16, 8),
	}
	for _, tc := range []struct {
		name       string
		config     string
		weights    []*st.TensorData
		missing    string
		wantVision bool
		wantErr    string
	}{
		{name: "text export", config: vision},
		{name: "complete", config: vision, weights: weights, wantVision: true},
		{name: "no config", weights: weights, wantErr: "vision_encoder"},
		{name: "invalid config", config: `{"patch_size":14}`, weights: weights, wantErr: "vision dimensions"},
		{name: "patch only", config: vision, weights: weights[:1], wantErr: "vision_encoder.ln_pre.weight"},
		{name: "no patch", config: vision, weights: weights[1:], wantErr: "vision_encoder.patch_conv.weight"},
		{name: "wrong patch shape", config: strings.Replace(vision, `"patch_size":14`, `"patch_size":7`, 1), weights: weights, wantErr: "patch_conv.weight has shape"},
		{name: "missing adapter", config: vision, weights: weights, missing: "vision_language_adapter.w_out.weight"},
		{name: "missing merger", config: vision, weights: weights, missing: "patch_merger.merging_layer.weight"},
		{name: "partial encoder", config: vision, weights: weights, missing: layer + "attention.wq.weight"},
		{name: "missing second layer", config: strings.Replace(vision, `"num_hidden_layers":1`, `"num_hidden_layers":2`, 1), weights: weights, wantErr: "vision_encoder.transformer.layers.1."},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			params := text
			if tc.config != "" {
				params = strings.TrimSuffix(text, "}") + `,"vision_encoder":` + tc.config + "}"
			}
			if err := os.WriteFile(filepath.Join(dir, "params.json"), []byte(params), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "tekken.json"), []byte(`{}`), 0o644); err != nil {
				t.Fatal(err)
			}
			tensors := []*st.TensorData{nemoBF16("norm.weight", 8)}
			for _, w := range tc.weights {
				if w.Name != tc.missing {
					tensors = append(tensors, w)
				}
			}
			createTestSafetensors(t, filepath.Join(dir, "consolidated.safetensors"), tensors)
			var manifest *ManifestInfo
			write := func(_ context.Context, _ string, info ManifestInfo) error {
				manifest = &info
				return nil
			}
			store := newCaptureStore()
			err := Create(t.Context(), "nemo", dir, testPipelineOptions(), store, write, func(string) {})
			if wantErr := cmp.Or(tc.wantErr, tc.missing); wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), wantErr) || manifest != nil {
					t.Fatalf("error = %v, wrote manifest = %v, want failure naming %q before manifest", err, manifest != nil, wantErr)
				}
				return
			}
			if err != nil || manifest == nil {
				t.Fatalf("error = %v, want manifest", err)
			}
			if caps := manifest.ModelConfig.Capabilities; slices.Contains(caps, "vision") != tc.wantVision {
				t.Errorf("capabilities = %v, want vision = %v", caps, tc.wantVision)
			}
			for _, w := range tc.weights {
				if _, ok := store.blobs[w.Name]; !ok {
					t.Errorf("import omitted %s", w.Name)
				}
			}
		})
	}
}

func TestNemoChonkImportPlan(t *testing.T) {
	dir := writeNemoChonkSource(t, 2)
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := inv.Config.Architecture(); got != nemoChonkArchitecture {
		t.Fatalf("architecture = %q, want %q", got, nemoChonkArchitecture)
	}
	var config map[string]any
	if err := json.Unmarshal(inv.RawConfig, &config); err != nil {
		t.Fatal(err)
	}
	if config["dim"] != float64(64) || config["bos_token_id"] != float64(1) || config["eos_token_id"] != float64(2) {
		t.Fatalf("config keeps params.json with tekken control tokens, got %v", config)
	}

	class, err := Classify(inv, "")
	if err != nil {
		t.Fatal(err)
	}
	if class.Kind != SourcePrequantized || class.Quantize != "mxfp4" {
		t.Fatalf("classification = %v %q, want prequantized mxfp4", class.Kind, class.Quantize)
	}
	if _, err := Classify(inv, "int4"); err == nil {
		t.Fatal("requantizing the published MXFP4 experts succeeded")
	}

	specs, err := Plan(inv, class, nil)
	if err != nil {
		t.Fatal(err)
	}
	byName := make(map[string]BlobSpec)
	for _, spec := range specs {
		byName[spec.Name] = spec
	}
	var names []string
	for name := range byName {
		names = append(names, name)
	}
	slices.Sort(names)
	want := []string{"layers.1.ffn.ffn.w1.weight", "layers.2.experts.w1.weight", "layers.2.experts.w2.weight", "mtp_layers.0.experts.w1.weight", "mtp_layers.0.experts.w2.weight", "mtp_norm.weight"}
	if !slices.Equal(names, want) {
		t.Fatalf("blobs = %v, want %v", names, want)
	}

	dense := byName["layers.1.ffn.ffn.w1.weight"]
	if dense.Metadata["quant_type"] != "mxfp8" || len(dense.Tensors) != 2 ||
		dense.Tensors[0].Transform != TransformGridE4M3 || !slices.Equal(dense.Tensors[0].OutShape, []int32{4, 16}) ||
		dense.Tensors[1].Name != "layers.1.ffn.ffn.w1.weight.scale" || dense.Tensors[1].Transform != TransformE8M0FromF32 {
		t.Fatalf("FP8-scaled trunk weight plan = %+v", dense)
	}

	w1 := byName["layers.2.experts.w1.weight"]
	if w1.Metadata["quant_type"] != "mxfp4" || w1.Metadata["group_size"] != "32" {
		t.Fatalf("expert metadata = %v", w1.Metadata)
	}
	if len(w1.Tensors) != 2 {
		t.Fatalf("expert bank has %d tensors, want weight and scale", len(w1.Tensors))
	}
	weight, scale := w1.Tensors[0], w1.Tensors[1]
	if weight.Transform != TransformStackExperts || weight.OutDtype != "U32" || !slices.Equal(weight.OutShape, []int32{2, 32, 4}) {
		t.Fatalf("stacked weight = %s %s %v", weight.Transform, weight.OutDtype, weight.OutShape)
	}
	if scale.Name != "layers.2.experts.w1.weight.scale" || scale.OutDtype != "U8" || !slices.Equal(scale.OutShape, []int32{2, 32, 1}) {
		t.Fatalf("stacked scale = %s %s %v", scale.Name, scale.OutDtype, scale.OutShape)
	}
	if weight.Sources[0].Name != "layers.2.experts.0.w1.weight" || weight.Sources[1].Name != "layers.2.experts.1.w1.weight" {
		t.Fatalf("experts stacked out of order: %s, %s", weight.Sources[0].Name, weight.Sources[1].Name)
	}
}

func TestNemoChonkImportRejectsGaps(t *testing.T) {
	dir := writeNemoChonkSource(t, 2)
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	delete(inv.Tensors, "layers.2.experts.0.w2.weight_scale")
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("expert without a scale planned")
	}

	inv, err = ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	delete(inv.Tensors, "layers.2.experts.0.w1.weight")
	delete(inv.Tensors, "layers.2.experts.0.w1.weight_scale")
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("bank missing expert 0 planned")
	}

	// A bank one expert short must not pass by counting what it has.
	inv, err = ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	delete(inv.Tensors, "layers.2.experts.1.w2.weight")
	delete(inv.Tensors, "layers.2.experts.1.w2.weight_scale")
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("w2 bank missing its last expert planned")
	}

	// W1 emitting 8 features where W2 takes 32 must not chain.
	inv, err = ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	for name, tensor := range inv.Tensors {
		if strings.HasPrefix(name, "layers.2.experts.") && strings.Contains(name, ".w1.") {
			tensor.Shape = []int32{8, tensor.Shape[1]}
			inv.Tensors[name] = tensor
		}
	}
	if _, err := planNemoChonk(inv, ""); err == nil || !strings.Contains(err.Error(), "do not chain") {
		t.Fatalf("mismatched W1 and W2 planned: %v", err)
	}

	// Renamed projections and a routed layer without banks are refused too.
	inv, err = ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	for name, tensor := range inv.Tensors {
		if strings.HasPrefix(name, "layers.2.experts.") && strings.Contains(name, ".w2.") {
			delete(inv.Tensors, name)
			renamed := strings.Replace(name, ".w2.", ".w3.", 1)
			tensor.Name = renamed
			inv.Tensors[renamed] = tensor
		}
	}
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("w3 bank planned in place of w2")
	}
	inv, err = ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	for name := range inv.Tensors {
		if strings.HasPrefix(name, "layers.2.experts.") {
			delete(inv.Tensors, name)
		}
	}
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("routed layer without expert banks planned")
	}
}

func TestNemoChonkRequiresTekken(t *testing.T) {
	dir := writeNemoChonkSource(t, 1)
	if err := os.Remove(filepath.Join(dir, "tekken.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadInventory(dir); err == nil || !strings.Contains(err.Error(), "tekken.json") {
		t.Fatalf("checkpoint without tekken.json read: %v", err)
	}
}

func TestNemoChonkConfigFiles(t *testing.T) {
	dir := writeNemoChonkSource(t, 1)
	names, err := SafetensorsConfigFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(names, "tekken.json") {
		t.Fatalf("config files %v lack tekken.json", names)
	}
	files, err := SafetensorsWeightFiles(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(files, []string{"consolidated.safetensors"}) {
		t.Fatalf("weight files = %v", files)
	}
}

func TestNemoChonkImportModelOptNVFP4Trunk(t *testing.T) {
	dir := writeNemoChonkSource(t, 1)
	shard := filepath.Join(dir, "consolidated-nvfp4.safetensors")
	createTestSafetensors(t, shard, []*st.TensorData{
		st.NewTensorDataFromBytes("layers.0.attention.wq.weight", "U8", []int32{4, 32}, make([]byte, 4*32)),
		st.NewTensorDataFromBytes("layers.0.attention.wq.weight_scale", "F8_E4M3", []int32{4, 4}, make([]byte, 4*4)),
		st.NewTensorDataFromBytes("layers.0.attention.wq.weight_scale_2", "F32", []int32{}, encodeFloat32s(0.5)),
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	class, err := Classify(inv, "")
	if err != nil {
		t.Fatal(err)
	}
	specs, err := Plan(inv, class, nil)
	if err != nil {
		t.Fatal(err)
	}
	var got *BlobSpec
	for i := range specs {
		if specs[i].Name == "layers.0.attention.wq.weight.scale" || specs[i].Name == "layers.0.attention.wq.weight_scale_2" {
			t.Fatalf("NVFP4 companion %s planned as its own blob", specs[i].Name)
		}
		if specs[i].Name == "layers.0.attention.wq.weight" {
			got = &specs[i]
		}
	}
	if got == nil {
		t.Fatal("NVFP4 trunk weight not planned")
	}
	if got.Metadata["quant_type"] != "nvfp4" || got.Metadata["group_size"] != "16" || len(got.Tensors) != 3 ||
		got.Tensors[0].Transform != TransformRepackFP4 || !slices.Equal(got.Tensors[0].OutShape, []int32{4, 8}) ||
		got.Tensors[1].Name != "layers.0.attention.wq.weight.scale" || got.Tensors[1].OutDtype != "U8" ||
		got.Tensors[2].Name != "layers.0.attention.wq.weight.global_scale" {
		t.Fatalf("NVFP4 trunk weight plan = %+v", *got)
	}

	delete(inv.Tensors, "layers.0.attention.wq.weight_scale")
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("global scale without block scales planned")
	}
}

func TestNemoChonkQuantizeTrunkMXFP8(t *testing.T) {
	dir := writeNemoChonkSource(t, 1)
	bf16 := func(name string, rows, cols int32) *st.TensorData {
		return st.NewTensorDataFromBytes(name, "BF16", []int32{rows, cols}, make([]byte, 2*rows*cols))
	}
	createTestSafetensors(t, filepath.Join(dir, "consolidated-trunk.safetensors"), []*st.TensorData{
		bf16("layers.0.attention.wq.weight", 4, 64),
		bf16("layers.0.attention.w_decay.weight", 2, 64),
		bf16("layers.2.attention.wo.weight", 4, 64),
		bf16("layers.2.attention.indexer.wq_b.weight", 4, 64),
		bf16("layers.3.gate.weight", 2, 64),
		bf16("layers.3.routed_expert_down_proj.weight", 4, 64),
		bf16("layers.3.shared_experts.w1.weight", 4, 64),
		bf16("mtp_layers.0.attention.wq.weight", 4, 64),
		bf16("mtp_linear.weight", 4, 64),
		bf16("output.weight", 8, 64),
		bf16("tok_embeddings.weight", 8, 64),
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Classify(inv, "int4"); err == nil {
		t.Fatal("int4 requantization of NemoChonk accepted")
	}
	class, err := Classify(inv, "mxfp8")
	if err != nil {
		t.Fatal(err)
	}
	specs, err := Plan(inv, class, nil)
	if err != nil {
		t.Fatal(err)
	}
	got := make(map[string]string)
	byName := make(map[string]BlobSpec)
	for _, spec := range specs {
		got[spec.Name] = spec.Tensors[0].Quantize
		byName[spec.Name] = spec
	}
	want := map[string]string{
		"layers.0.attention.wq.weight":            "mxfp8",
		"layers.2.attention.wo.weight":            "mxfp8",
		"layers.3.routed_expert_down_proj.weight": "mxfp8",
		"layers.3.shared_experts.w1.weight":       "mxfp8",
		"output.weight":                           "mxfp8",
		"layers.0.attention.w_decay.weight":       "",
		"layers.2.attention.indexer.wq_b.weight":  "",
		"layers.3.gate.weight":                    "",
		"tok_embeddings.weight":                   "",
		"mtp_layers.0.attention.wq.weight":        "",
		"mtp_linear.weight":                       "",
		"mtp_norm.weight":                         "",
	}
	for name, q := range want {
		if g, ok := got[name]; !ok || g != q {
			t.Errorf("%s quantize = %q (planned %v), want %q", name, g, ok, q)
		}
	}
	grid, ok := byName["layers.1.ffn.ffn.w1.weight"]
	if !ok || grid.Tensors[0].Quantize != "" || grid.Tensors[0].Transform != TransformGridE4M3 {
		t.Errorf("FP8-grid weight not kept on its grid: %+v", grid)
	}
}

func TestNemoChonkIsSafetensorsModelDir(t *testing.T) {
	if !IsSafetensorsModelDir(writeNemoChonkSource(t, 1)) {
		t.Fatal("Mistral-native NemoChonk directory not recognized as a safetensors import")
	}
}

func TestNemoChonkNVFP4Guards(t *testing.T) {
	nvfp4 := func(base string) []*st.TensorData {
		return []*st.TensorData{
			st.NewTensorDataFromBytes(base+".weight", "U8", []int32{4, 32}, make([]byte, 4*32)),
			st.NewTensorDataFromBytes(base+".weight_scale", "F8_E4M3", []int32{4, 4}, make([]byte, 4*4)),
			st.NewTensorDataFromBytes(base+".weight_scale_2", "F32", []int32{}, encodeFloat32s(0.5)),
		}
	}

	// The router is read as a plain array, so a quantized router must not import.
	dir := writeNemoChonkSource(t, 1)
	createTestSafetensors(t, filepath.Join(dir, "consolidated-router.safetensors"), nvfp4("layers.3.gate"))
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("NVFP4 router planned")
	}

	// The FP8 grid path is refused on the router too.
	dir = writeNemoChonkSource(t, 1)
	createTestSafetensors(t, filepath.Join(dir, "consolidated-router-fp8.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("layers.3.gate.weight", "BF16", []int32{2, 64}, make([]byte, 2*2*64)),
		st.NewTensorDataFromBytes("layers.3.gate.qscale_weight", "F32", []int32{2, 2}, encodeFloat32s(1, 1, 1, 1)),
	})
	if inv, err = ReadInventory(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := planNemoChonk(inv, ""); err == nil {
		t.Fatal("FP8-grid router planned")
	}

	// Packed [4, 32] holds 64 values per row: group 16 needs [4, 4] scales.
	for _, shape := range [][]int32{{4, 2}, {2, 4}} {
		dir = writeNemoChonkSource(t, 1)
		createTestSafetensors(t, filepath.Join(dir, "consolidated-scales.safetensors"), []*st.TensorData{
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight", "U8", []int32{4, 32}, make([]byte, 4*32)),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale", "F8_E4M3", shape, make([]byte, shape[0]*shape[1])),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale_2", "F32", []int32{}, encodeFloat32s(0.5)),
		})
		if inv, err = ReadInventory(dir); err != nil {
			t.Fatal(err)
		}
		if _, err := planNemoChonk(inv, ""); err == nil || !strings.Contains(err.Error(), "NVFP4 scales") {
			t.Errorf("NVFP4 scales %v planned: %v", shape, err)
		}
	}

	// The block scales are E4M3 and the global scale one F32.
	for name, tensors := range map[string][]*st.TensorData{
		"F32 block scales": {
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight", "U8", []int32{4, 32}, make([]byte, 4*32)),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale", "F32", []int32{4, 4}, make([]byte, 4*4*4)),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale_2", "F32", []int32{}, encodeFloat32s(0.5)),
		},
		"per-row global scale": {
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight", "U8", []int32{4, 32}, make([]byte, 4*32)),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale", "F8_E4M3", []int32{4, 4}, make([]byte, 4*4)),
			st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale_2", "F32", []int32{4}, encodeFloat32s(0.5, 0.5, 0.5, 0.5)),
		},
	} {
		dir = writeNemoChonkSource(t, 1)
		createTestSafetensors(t, filepath.Join(dir, "consolidated-bad.safetensors"), tensors)
		if inv, err = ReadInventory(dir); err != nil {
			t.Fatal(err)
		}
		if _, err := planNemoChonk(inv, ""); err == nil {
			t.Errorf("%s planned", name)
		}
	}

	// U32 packs eight values: [4, 8] holds the same 64 per row.
	dir = writeNemoChonkSource(t, 1)
	createTestSafetensors(t, filepath.Join(dir, "consolidated-u32.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("layers.5.attention.wq.weight", "U32", []int32{4, 8}, make([]byte, 4*8*4)),
		st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale", "F8_E4M3", []int32{4, 4}, make([]byte, 4*4)),
		st.NewTensorDataFromBytes("layers.5.attention.wq.weight_scale_2", "F32", []int32{}, encodeFloat32s(0.5)),
	})
	if inv, err = ReadInventory(dir); err != nil {
		t.Fatal(err)
	}
	if _, err := planNemoChonk(inv, ""); err != nil {
		t.Errorf("U32-packed NVFP4 weight refused: %v", err)
	}

	// A weight carrying both an FP8 grid sidecar and an NVFP4 global scale
	// imports as NVFP4; the sidecar is dropped.
	dir = writeNemoChonkSource(t, 1)
	tensors := nvfp4("layers.5.attention.wq")
	tensors = append(tensors, st.NewTensorDataFromBytes("layers.5.attention.wq.qscale_weight", "F32", []int32{4, 2}, encodeFloat32s(1, 1, 1, 1, 1, 1, 1, 1)))
	createTestSafetensors(t, filepath.Join(dir, "consolidated-both.safetensors"), tensors)
	if inv, err = ReadInventory(dir); err != nil {
		t.Fatal(err)
	}
	specs, err := planNemoChonk(inv, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, spec := range specs {
		if strings.HasPrefix(spec.Name, "layers.5.attention.wq") && (spec.Name != "layers.5.attention.wq.weight" || spec.Metadata["quant_type"] != "nvfp4") {
			t.Fatalf("weight with both scales planned as %s %v", spec.Name, spec.Metadata)
		}
	}
}

// An unrelated params.json does not turn another layout into a Mistral-native
// import: the Laya layout keeps its weights and imports as before.
func TestNemoChonkParamsJSONDoesNotOverrideOtherLayouts(t *testing.T) {
	dir := t.TempDir()
	for name, data := range map[string]string{
		"rl_agent_config.json":            `{"encoder":"answerdotai/ModernBERT-large","max_len":512,"head_layers":2}`,
		"encoder/config.json":             `{"model_type":"modernbert","hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"vocab_size":50368}`,
		"tokenizer/tokenizer.json":        `{"model":{"type":"BPE"}}`,
		"tokenizer/tokenizer_config.json": `{"cls_token":"[CLS]","sep_token":"[SEP]","mask_token":"[MASK]"}`,
		"params.json":                     `{"dim": 8}`,
	} {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("encoder.final_norm.weight", "F16", []int32{8}, make([]byte, 16)),
	})
	files, err := SafetensorsWeightFiles(dir)
	if err != nil || !slices.Equal(files, []string{"model.safetensors"}) {
		t.Fatalf("weight files %v, err %v", files, err)
	}
	write := func(context.Context, string, ManifestInfo) error { return nil }
	if err := Create(t.Context(), "laya", dir, testPipelineOptions(), newCaptureStore(), write, func(string) {}); err != nil {
		t.Fatal(err)
	}
}

// "01" also names expert 1: it must not replace it in a bank whose count
// still looks right.
func TestNemoChonkDuplicateExpert(t *testing.T) {
	dir := writeNemoChonkSource(t, 2)
	createTestSafetensors(t, filepath.Join(dir, "consolidated-dup.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("layers.2.experts.01.w1.weight", "U8", []int32{32, 16}, make([]byte, 32*16)),
		st.NewTensorDataFromBytes("layers.2.experts.01.w1.weight_scale", "U8", []int32{32, 1}, make([]byte, 32)),
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := planNemoChonk(inv, ""); err == nil || !strings.Contains(err.Error(), "twice") {
		t.Fatalf("expert 01 beside expert 1: %v", err)
	}
}
