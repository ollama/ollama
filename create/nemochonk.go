package create

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/nemochonk"
)

const nemoChonkArchitecture = "NemoChonkForCausalLM"

// Mistral publishes NemoChonk (Mistral 5) only in its native format:
// params.json, tekken.json and consolidated-*.safetensors. A directory is read
// that way only when params.json is its sole model descriptor, so config.json
// and rl_agent_config.json layouts keep importing as before.
func isMistralNativeDir(dir string) bool {
	for _, name := range []string{"config.json", "rl_agent_config.json"} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			return false
		}
	}
	_, err := os.Stat(filepath.Join(dir, "params.json"))
	return err == nil
}

// readMistralNativeConfig keeps params.json verbatim as the model config and
// adds the descriptor Ollama dispatches on, plus the tekken control tokens.
func readMistralNativeConfig(dir string) (sourceModelConfig, json.RawMessage, error) {
	data, err := os.ReadFile(filepath.Join(dir, "params.json"))
	if err != nil {
		return sourceModelConfig{}, nil, err
	}
	var params map[string]any
	if err := json.Unmarshal(data, &params); err != nil {
		return sourceModelConfig{}, nil, fmt.Errorf("parse params.json: %w", err)
	}
	if params["hybrid_layer_pattern"] == nil || params["gdp"] == nil {
		return sourceModelConfig{}, nil, fmt.Errorf("unsupported Mistral-format checkpoint: only NemoChonk (hybrid_layer_pattern with gdp) is supported")
	}
	// The runner's tokenizer is tekken.json.
	if _, err := os.Stat(filepath.Join(dir, "tekken.json")); err != nil {
		return sourceModelConfig{}, nil, fmt.Errorf("NemoChonk checkpoint needs tekken.json: %w", err)
	}
	cfg := sourceModelConfig{ModelType: "nemochonk", Architectures: []string{nemoChonkArchitecture}}
	params["architectures"] = cfg.Architectures
	params["model_type"] = cfg.ModelType
	// tekken's <s> and </s>.
	params["bos_token_id"] = 1
	params["eos_token_id"] = 2
	raw, err := json.Marshal(params)
	return cfg, raw, err
}

// A text-only export may retain vision_encoder in params.json. Once any
// vision weights are present, the runner needs the entire tower and adapter,
// even to load the model for text generation.
func nemoChonkVision(inv Inventory) (bool, error) {
	for name := range inv.Tensors {
		prefix, _, _ := strings.Cut(name, ".")
		switch prefix {
		case "vision_encoder", "vision_language_adapter", "patch_merger", "pre_mm_projector_norm":
			return true, validateNemoChonkVision(inv)
		}
	}
	return false, nil
}

func validateNemoChonkVision(inv Inventory) error {
	var cfg struct {
		VocabSize int32                   `json:"vocab_size"`
		Vision    *nemochonk.VisionConfig `json:"vision_encoder"`
	}
	if err := json.Unmarshal(inv.RawConfig, &cfg); err != nil {
		return fmt.Errorf("parse NemoChonk vision config: %w", err)
	}
	v := cfg.Vision
	if v == nil {
		return fmt.Errorf("NemoChonk vision tensors without a vision_encoder config")
	}
	if err := v.Validate(cfg.VocabSize); err != nil {
		return err
	}

	for _, name := range []string{
		"vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight",
		"pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight",
		"vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight",
	} {
		if !inv.Has(name) {
			return fmt.Errorf("NemoChonk vision is missing tensor %s", name)
		}
	}
	shape := inv.Tensors["vision_encoder.patch_conv.weight"].Shape
	if !slices.Equal(shape, []int32{int32(v.Width), int32(v.Channels), int32(v.Patch), int32(v.Patch)}) {
		return fmt.Errorf("NemoChonk vision_encoder.patch_conv.weight has shape %v", shape)
	}
	for i := range v.Layers {
		prefix := fmt.Sprintf("vision_encoder.transformer.layers.%d.", i)
		for _, proj := range []string{
			"attention_norm", "ffn_norm", "attention.wq", "attention.wk", "attention.wv", "attention.wo",
			"feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
		} {
			name := prefix + proj + ".weight"
			if !inv.Has(name) {
				return fmt.Errorf("NemoChonk vision is missing tensor %s", name)
			}
		}
	}
	return nil
}

// mistralNativeShards lists consolidated*.safetensors, the native shards, for
// a directory without an index.
func mistralNativeShards(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var files []string
	for _, entry := range entries {
		name := entry.Name()
		if !entry.IsDir() && strings.HasPrefix(name, "consolidated") && strings.HasSuffix(name, ".safetensors") {
			files = append(files, name)
		}
	}
	return files, nil
}

// planNemoChonk keeps tensors under their Mistral names. Weights with an
// FP8 block scale move onto that grid as MXFP8, and each layer's MXFP4 experts
// are stacked into one bank per projection. With trunk "mxfp8", the remaining
// BF16 trunk matrices are quantized to MXFP8.
func planNemoChonk(inv Inventory, trunk string) ([]BlobSpec, error) {
	if trunk != "" && trunk != "mxfp4" && trunk != "mxfp8" {
		return nil, fmt.Errorf("NemoChonk supports --quantize mxfp8 only, got %q", trunk)
	}
	// Banks are keyed by "<group>.<proj>", e.g. layers.3.experts.w1.
	banks := make(map[string]map[int]SourceTensor)
	var specs []BlobSpec
	for _, name := range sortedTensorNames(inv) {
		t := inv.Tensors[name]
		if strings.HasSuffix(name, ".weight_scale") {
			continue
		}
		if group, idx, proj, ok := nemoChonkExpertName(name); ok {
			if t.Dtype != "U8" || len(t.Shape) != 2 || t.Shape[1]%4 != 0 {
				return nil, fmt.Errorf("NemoChonk expert %s is not packed MXFP4 (%s %v)", name, t.Dtype, t.Shape)
			}
			scale, ok := inv.Tensors[strings.TrimSuffix(name, ".weight")+".weight_scale"]
			if !ok || scale.Dtype != "U8" || len(scale.Shape) != 2 || scale.Shape[0] != t.Shape[0] || scale.Shape[1]*16 != t.Shape[1] {
				return nil, fmt.Errorf("NemoChonk expert %s has no matching E8M0 block-32 scale", name)
			}
			key := group + "." + proj
			if banks[key] == nil {
				banks[key] = make(map[int]SourceTensor)
			}
			if _, dup := banks[key][idx]; dup {
				return nil, fmt.Errorf("NemoChonk expert bank %s has expert %d twice", key, idx)
			}
			banks[key][idx] = t
			continue
		}
		if strings.HasSuffix(name, ".qscale_weight") || strings.HasSuffix(name, ".weight_scale_2") || strings.HasSuffix(name, ".input_scale") {
			continue
		}
		// ModelOpt NVFP4 weights carry a global scale.
		if base, ok := strings.CutSuffix(name, ".weight"); ok && inv.Has(base+".weight_scale_2") {
			if !nemoChonkQuantizable(name) {
				return nil, fmt.Errorf("NemoChonk tensor %s is quantized, but the runner reads it unquantized", name)
			}
			spec, _, ok := matchPrequant(name, inv)
			if !ok || spec.Metadata["quant_type"] != "nvfp4" {
				return nil, fmt.Errorf("NemoChonk weight %s (%s %v) has a global scale but is not ModelOpt NVFP4", name, t.Dtype, t.Shape)
			}
			if spec.Metadata["group_size"] == "" {
				spec.Metadata["group_size"] = "16"
			}
			// FP4 values are packed two per U8 or eight per U32, with one block
			// scale per group.
			perElement := map[string]int32{"U8": 2, "U32": 8}[t.Dtype]
			scale, global := inv.Tensors[base+".weight_scale"], inv.Tensors[base+".weight_scale_2"]
			group, err := strconv.Atoi(spec.Metadata["group_size"])
			if err != nil || group <= 0 || perElement == 0 || len(t.Shape) != 2 || (perElement*t.Shape[1])%int32(group) != 0 ||
				!(isE4M3Dtype(scale.Dtype) || scale.Dtype == "U8") ||
				!slices.Equal(scale.Shape, []int32{t.Shape[0], perElement * t.Shape[1] / int32(group)}) {
				return nil, fmt.Errorf("NemoChonk weight %s (%s %v) has NVFP4 scales %s %v that do not match group size %s", name, t.Dtype, t.Shape, scale.Dtype, scale.Shape, spec.Metadata["group_size"])
			}
			if global.Dtype != "F32" || (len(global.Shape) != 0 && !slices.Equal(global.Shape, []int32{1})) {
				return nil, fmt.Errorf("NemoChonk weight %s has a global scale %s %v, want one F32", name, global.Dtype, global.Shape)
			}
			specs = append(specs, spec)
			continue
		}
		// Trunk weights published in BF16 with an FP8 block scale run on that
		// FP8 grid in the reference: import them as MXFP8 on the same grid.
		if scale, ok := inv.Tensors[strings.TrimSuffix(name, ".weight")+".qscale_weight"]; ok && strings.HasSuffix(name, ".weight") {
			if !nemoChonkQuantizable(name) {
				return nil, fmt.Errorf("NemoChonk tensor %s has an FP8 block scale, but the runner reads it unquantized", name)
			}
			if t.Dtype != "BF16" || len(t.Shape) != 2 || t.Shape[1]%32 != 0 || scale.Dtype != "F32" ||
				!slices.Equal(scale.Shape, []int32{t.Shape[0], t.Shape[1] / 32}) {
				return nil, fmt.Errorf("NemoChonk weight %s (%s %v) has an unsupported FP8 block scale %s %v", name, t.Dtype, t.Shape, scale.Dtype, scale.Shape)
			}
			specs = append(specs, BlobSpec{
				Name:     name,
				Metadata: map[string]string{"quant_type": "mxfp8", "group_size": "32"},
				Tensors: []TensorSpec{
					{Name: name, Sources: []SourceTensor{t, scale}, Transform: TransformGridE4M3, OutDtype: "U32", OutShape: []int32{t.Shape[0], t.Shape[1] / 4}},
					{Name: name + ".scale", Sources: []SourceTensor{scale}, Transform: TransformE8M0FromF32, OutDtype: "U8", OutShape: scale.Shape},
				},
			})
			continue
		}
		switch t.Dtype {
		case "BF16", "F16", "F32":
			q := ""
			if trunk == "mxfp8" && nemoChonkTrunkMatrix(name, t) {
				q = "mxfp8"
			}
			specs = append(specs, BlobSpec{Name: name, Tensors: []TensorSpec{{Name: name, Sources: []SourceTensor{t}, Quantize: q}}})
		default:
			return nil, fmt.Errorf("NemoChonk tensor %s has unexpected dtype %s", name, t.Dtype)
		}
	}

	var params struct {
		Pattern string `json:"hybrid_layer_pattern"`
		MoE     struct {
			NumExperts int `json:"num_experts"`
		} `json:"moe"`
		MTP *struct {
			NumLayers int  `json:"n_layers"`
			IsMoE     bool `json:"is_moe"`
		} `json:"mtp"`
	}
	if err := json.Unmarshal(inv.RawConfig, &params); err != nil {
		return nil, fmt.Errorf("parse NemoChonk params: %w", err)
	}
	// Every MoE layer, filed under its mixer's sublayer, and an MoE MTP head
	// need exactly a w1 and a w2 bank.
	want := make(map[string]bool)
	for i := range len(params.Pattern) {
		if params.Pattern[i] == 'E' && i > 0 {
			want[fmt.Sprintf("layers.%d.experts", i-1)] = true
		}
	}
	if params.MTP != nil && (params.MTP.NumLayers < 0 || params.MTP.NumLayers > len(inv.Tensors)) {
		return nil, fmt.Errorf("NemoChonk params has %d MTP layers", params.MTP.NumLayers)
	}
	if params.MTP != nil && params.MTP.IsMoE {
		for i := range params.MTP.NumLayers {
			want[fmt.Sprintf("mtp_layers.%d.experts", i)] = true
		}
	}
	if len(want) > 0 && params.MoE.NumExperts <= 0 {
		return nil, fmt.Errorf("NemoChonk checkpoint has MoE layers but no moe.num_experts")
	}
	for group := range want {
		for _, proj := range []string{"w1", "w2"} {
			if banks[group+"."+proj] == nil {
				return nil, fmt.Errorf("NemoChonk layer %s has no %s expert bank", strings.TrimSuffix(group, ".experts"), proj)
			}
		}
	}
	for key := range banks {
		group, proj, _ := strings.Cut(key, ".experts.")
		if !want[group+".experts"] || (proj != "w1" && proj != "w2") {
			return nil, fmt.Errorf("NemoChonk expert bank %s is not one the hybrid pattern expects", key)
		}
	}
	// W1 maps the routed latent to the expert hidden width and W2 back; each
	// packed byte holds two values.
	for group := range want {
		w1, ok1 := banks[group+".w1"][0]
		w2, ok2 := banks[group+".w2"][0]
		if !ok1 || !ok2 {
			continue // the bank checks below name the missing expert
		}
		hidden, latent := w1.Shape[0], w1.Shape[1]*2
		if len(w2.Shape) != 2 || w2.Shape[0] != latent || w2.Shape[1]*2 != hidden {
			return nil, fmt.Errorf("NemoChonk experts of %s do not chain: w1 %v, w2 %v", group, w1.Shape, w2.Shape)
		}
		layer := strings.TrimSuffix(group, ".experts")
		if down, ok := inv.Tensors[layer+".routed_expert_down_proj.weight"]; ok && (len(down.Shape) != 2 || down.Shape[0] != latent) {
			return nil, fmt.Errorf("NemoChonk experts of %s take %d latent values, but the routed projection gives %v", group, latent, down.Shape)
		}
	}
	for _, key := range sortedKeys(banks) {
		experts := banks[key]
		count := params.MoE.NumExperts
		if len(experts) != count {
			return nil, fmt.Errorf("NemoChonk expert bank %s has %d experts, want %d", key, len(experts), count)
		}
		weights := make([]SourceTensor, count)
		scales := make([]SourceTensor, count)
		for i := range count {
			w, ok := experts[i]
			if !ok {
				return nil, fmt.Errorf("NemoChonk expert bank %s lacks expert %d", key, i)
			}
			s := inv.Tensors[strings.TrimSuffix(w.Name, ".weight")+".weight_scale"]
			if i > 0 && (!slices.Equal(w.Shape, weights[0].Shape) || !slices.Equal(s.Shape, scales[0].Shape)) {
				return nil, fmt.Errorf("NemoChonk expert bank %s has mismatched expert shapes", key)
			}
			weights[i], scales[i] = w, s
		}
		base := key + ".weight"
		specs = append(specs, BlobSpec{
			Name:     base,
			Metadata: map[string]string{"quant_type": "mxfp4", "group_size": "32"},
			Tensors: []TensorSpec{
				{Name: base, Sources: weights, Transform: TransformStackExperts, OutDtype: "U32", OutShape: []int32{int32(count), weights[0].Shape[0], weights[0].Shape[1] / 4}},
				{Name: base + ".scale", Sources: scales, Transform: TransformStackExperts, OutDtype: "U8", OutShape: []int32{int32(count), scales[0].Shape[0], scales[0].Shape[1]}},
			},
		})
	}
	return specs, nil
}

// nemoChonkExpertName parses [mtp_]layers.<n>.experts.<e>.<proj>.weight into
// the bank [mtp_]layers.<n>.experts, expert e and projection proj.
func nemoChonkExpertName(name string) (group string, idx int, proj string, ok bool) {
	root := "layers."
	if strings.HasPrefix(name, "mtp_layers.") {
		root = "mtp_layers."
	}
	rest, found := strings.CutPrefix(name, root)
	if !found {
		return "", 0, "", false
	}
	layer, rest, found := strings.Cut(rest, ".experts.")
	if !found {
		return "", 0, "", false
	}
	expert, rest, found := strings.Cut(rest, ".")
	if !found {
		return "", 0, "", false
	}
	proj, found = strings.CutSuffix(rest, ".weight")
	if !found || strings.Contains(proj, ".") {
		return "", 0, "", false
	}
	if _, err := strconv.Atoi(layer); err != nil {
		return "", 0, "", false
	}
	idx, err := strconv.Atoi(expert)
	if err != nil || idx < 0 {
		return "", 0, "", false
	}
	return root + layer + ".experts", idx, proj, true
}

// nemoChonkLinearProj returns the root and projection of a block weight the
// runner loads as a linear layer.
func nemoChonkLinearProj(name string) (root, proj string, ok bool) {
	root = "layers."
	if strings.HasPrefix(name, "mtp_layers.") {
		root = "mtp_layers."
	}
	rest, found := strings.CutPrefix(name, root)
	if !found {
		return "", "", false
	}
	if _, proj, found = strings.Cut(rest, "."); !found {
		return "", "", false
	}
	switch proj {
	case "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
		"attention.wo_gate.weight", "attention.w_decay.weight", "attention.w_beta.weight",
		"attention.indexer.wq_b.weight", "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
		"routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
		"shared_experts.w1.weight", "shared_experts.w2.weight", "ffn.ffn.w1.weight", "ffn.ffn.w2.weight":
		return root, proj, true
	}
	return "", "", false
}

// nemoChonkQuantizable reports whether the runner can load name quantized.
func nemoChonkQuantizable(name string) bool {
	if name == "output.weight" || name == "mtp_linear.weight" {
		return true
	}
	_, _, ok := nemoChonkLinearProj(name)
	return ok
}

// nemoChonkTrunkMatrix reports the BF16 matrices --quantize mxfp8 converts:
// block projections other than the indexer and GDP decay/beta, and the output
// head. The MTP head keeps its precision.
func nemoChonkTrunkMatrix(name string, t SourceTensor) bool {
	if t.Dtype != "BF16" || len(t.Shape) != 2 || t.Shape[1]%32 != 0 {
		return false
	}
	if name == "output.weight" {
		return true
	}
	root, proj, ok := nemoChonkLinearProj(name)
	if !ok || root != "layers." {
		return false
	}
	switch proj {
	case "attention.w_decay.weight", "attention.w_beta.weight",
		"attention.indexer.wq_b.weight", "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight":
		return false
	}
	return true
}
