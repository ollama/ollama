package create

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func specByName(specs []BlobSpec, name string) (BlobSpec, bool) {
	for _, s := range specs {
		if s.Name == name {
			return s, true
		}
	}
	return BlobSpec{}, false
}

func inputByOutput(spec BlobSpec, outputName string) (TensorSpec, bool) {
	for _, ts := range spec.Tensors {
		if ts.Name == outputName {
			return ts, true
		}
	}
	return TensorSpec{}, false
}

// sourceName returns the (single) source tensor name for a TensorSpec.
func sourceName(ts TensorSpec) string {
	if len(ts.Sources) == 0 {
		return ""
	}
	return ts.Sources[0].Name
}

func specNames(specs []BlobSpec) []string {
	names := make([]string, len(specs))
	for i, s := range specs {
		names[i] = s.Name
	}
	return names
}

func TestPlanPrequantizedMLX(t *testing.T) {
	cfg := sourceModelConfig{Quantization: sourceQuantization{Bits: 4, Mode: "affine", GroupSize: 32}}
	inv := newInventory(cfg, map[string]string{
		"l.weight":    "U32",
		"l.scales":    "BF16",
		"l.biases":    "BF16",
		"norm.weight": "BF16",
	})

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	// l.weight (fused with scales+biases) and norm.weight (pass-through).
	if len(specs) != 2 {
		t.Fatalf("got %d specs %v, want 2", len(specs), specNames(specs))
	}

	w, ok := specByName(specs, "l.weight")
	if !ok {
		t.Fatal("missing l.weight blob")
	}
	for _, want := range []string{"l.weight", "l.weight.scale", "l.weight.bias"} {
		in, ok := inputByOutput(w, want)
		if !ok {
			t.Fatalf("l.weight blob missing input %q", want)
		}
		if in.Transform != TransformNone {
			t.Errorf("%s transform = %q, want none", want, in.Transform)
		}
	}
	if w.Metadata["quant_type"] != "int4" || w.Metadata["group_size"] != "32" {
		t.Errorf("metadata = %v, want quant_type=int4 group_size=32 from config", w.Metadata)
	}
	if _, ok := specByName(specs, "norm.weight"); !ok {
		t.Error("norm.weight should pass through as its own blob")
	}
}

func TestPlanPrequantizedFlintEmbeddingBits(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
		want string
	}{
		{name: "int8 embedding", raw: `{"mlx_export":{"embedding_bits":8}}`, want: "int8"},
		{name: "int4 embedding", raw: `{"mlx_export":{"embedding_bits":4}}`, want: "int4"},
		{name: "missing bit width", raw: `{"mlx_export":{}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inv := newInventory(sourceModelConfig{
				Architectures: []string{"FlintForCausalLM"},
				Quantization:  sourceQuantization{Bits: 4, Mode: "affine", GroupSize: 64},
			}, map[string]string{
				"model.embed_tokens.weight":              "U32",
				"model.embed_tokens.scales":              "BF16",
				"model.embed_tokens.biases":              "BF16",
				"model.layers.0.self_attn.q_proj.weight": "U32",
				"model.layers.0.self_attn.q_proj.scales": "BF16",
				"model.layers.0.self_attn.q_proj.biases": "BF16",
			})
			inv.RawConfig = []byte(tc.raw)
			specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
			if tc.want == "" {
				if err == nil || !strings.Contains(err.Error(), "mlx_export.embedding_bits") {
					t.Fatalf("Plan() error = %v, want missing embedding bit width", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			embedding, ok := specByName(specs, "model.embed_tokens.weight")
			if !ok || embedding.Metadata["quant_type"] != tc.want {
				t.Errorf("embedding quant_type = %q, want %q", embedding.Metadata["quant_type"], tc.want)
			}
			projection, ok := specByName(specs, "model.layers.0.self_attn.q_proj.weight")
			if !ok || projection.Metadata["quant_type"] != "int4" {
				t.Errorf("projection quant_type = %q, want int4", projection.Metadata["quant_type"])
			}
		})
	}
}

func TestPlanPrequantizedModelOptNVFP4(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight":         "U8",
		"l.weight_scale":   "F8_E4M3",
		"l.weight_scale_2": "F32",
	})
	global := inv.Tensors["l.weight_scale_2"]
	global.Shape = nil
	inv.Tensors[global.Name] = global

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("got %d specs %v, want 1", len(specs), specNames(specs))
	}
	w := specs[0]
	if w.Name != "l.weight" {
		t.Fatalf("blob name = %q, want l.weight", w.Name)
	}

	weightIn, _ := inputByOutput(w, "l.weight")
	if weightIn.Transform != TransformRepackFP4 || weightIn.OutDtype != "U32" || !slices.Equal(weightIn.OutShape, []int32{128, 32}) {
		t.Errorf("weight input = %+v, want repack to U32 [128 32]", weightIn)
	}
	scaleIn, _ := inputByOutput(w, "l.weight.scale")
	if scaleIn.Transform != TransformRelabelU8 || scaleIn.OutDtype != "U8" {
		t.Errorf("scale input = %+v, want relabel to U8", scaleIn)
	}
	globalIn, ok := inputByOutput(w, "l.weight.global_scale")
	if !ok || globalIn.Transform != TransformScalarF32 {
		t.Errorf("global_scale input = %+v ok=%v, want scalar_f32 (stored as-is)", globalIn, ok)
	}
	if w.Metadata["quant_type"] != "nvfp4" {
		t.Errorf("quant_type = %q, want nvfp4", w.Metadata["quant_type"])
	}
	if _, ok := w.Metadata["group_size"]; ok {
		t.Errorf("ModelOpt should not default group_size: %v", w.Metadata)
	}
}

func TestPlanPrequantizedModelOptExpertBank(t *testing.T) {
	inv := newInventory(sourceModelConfig{Architectures: []string{"FlintForCausalLM"}}, map[string]string{
		"model.layers.2.mlp.experts.0.gate_proj.weight":         "U32",
		"model.layers.2.mlp.experts.0.gate_proj.weight_scale":   "U8",
		"model.layers.2.mlp.experts.0.gate_proj.weight_scale_2": "F32",
		"model.layers.2.mlp.experts.0.gate_proj.input_scale":    "F32",
		"model.layers.2.mlp.experts.1.gate_proj.weight":         "U32",
		"model.layers.2.mlp.experts.1.gate_proj.weight_scale":   "U8",
		"model.layers.2.mlp.experts.1.gate_proj.weight_scale_2": "F32",
		"model.layers.2.mlp.experts.1.gate_proj.input_scale":    "F32",
	})
	inv.ModelOpt.QuantAlgo = "NVFP4"
	for name, tensor := range inv.Tensors {
		if strings.HasSuffix(name, ".weight_scale_2") || strings.HasSuffix(name, ".input_scale") {
			tensor.Shape = []int32{1}
		}
		inv.Tensors[name] = tensor
	}

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("got blobs %v, want one expert bank", specNames(specs))
	}
	name := "model.layers.2.mlp.experts.gate_proj.weight"
	bank := specs[0]
	if bank.Name != "model.layers.2.mlp.experts" || bank.Metadata["quant_type"] != "nvfp4" {
		t.Fatalf("expert bank = %+v", bank)
	}
	if bank.Metadata["activation_quant"] != "nvfp4" {
		t.Fatalf("expert activation_quant = %q, want nvfp4", bank.Metadata["activation_quant"])
	}
	for _, tc := range []struct {
		name  string
		shape []int32
	}{
		{name, []int32{2, 128, 128}},
		{name + ".scale", []int32{2, 128, 128}},
		{name + ".global_scale", []int32{2}},
		{"model.layers.2.mlp.experts.gate_proj.weight.input_scale", []int32{2}},
	} {
		tensor, ok := inputByOutput(bank, tc.name)
		if !ok || tensor.Transform != TransformStackExperts || !slices.Equal(tensor.OutShape, tc.shape) || len(tensor.Sources) != 2 {
			t.Errorf("%s = %+v, want stacked %v", tc.name, tensor, tc.shape)
		}
	}
}

func TestPlanPrequantizedModelOptExpertActivationIrregularities(t *testing.T) {
	for _, tc := range []struct {
		name             string
		dtype            string
		shape            []int32
		withSecond       bool
		uncalibratedDown bool
	}{
		{name: "partial presence", dtype: "F32", shape: []int32{1}},
		{name: "BF16 scalar", dtype: "BF16", shape: []int32{1}, withSecond: true},
		{name: "per-channel", dtype: "F32", shape: []int32{128}, withSecond: true},
		{name: "uncalibrated sibling projection", dtype: "F32", shape: []int32{1}, withSecond: true, uncalibratedDown: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tensors := make(map[string]string)
			for expert := range 2 {
				base := fmt.Sprintf("model.layers.2.mlp.experts.%d.gate_proj", expert)
				tensors[base+".weight"] = "U32"
				tensors[base+".weight_scale"] = "U8"
				tensors[base+".weight_scale_2"] = "F32"
				if expert == 0 || tc.withSecond {
					tensors[base+".input_scale"] = tc.dtype
				}
				if tc.uncalibratedDown {
					down := fmt.Sprintf("model.layers.2.mlp.experts.%d.down_proj", expert)
					tensors[down+".weight"] = "U32"
					tensors[down+".weight_scale"] = "U8"
					tensors[down+".weight_scale_2"] = "F32"
				}
			}
			inv := newInventory(sourceModelConfig{Architectures: []string{"FlintForCausalLM"}}, tensors)
			for name, tensor := range inv.Tensors {
				if strings.HasSuffix(name, ".weight_scale_2") {
					tensor.Shape = []int32{1}
					inv.Tensors[name] = tensor
				}
				if strings.HasSuffix(name, ".input_scale") {
					tensor.Shape = tc.shape
					inv.Tensors[name] = tensor
				}
			}
			specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
			if err != nil {
				t.Fatalf("Plan() error = %v", err)
			}
			if len(specs) != 1 {
				t.Fatalf("blobs = %v, want one expert bank", specNames(specs))
			}
			bank := specs[0]
			if _, ok := inputByOutput(bank, "model.layers.2.mlp.experts.gate_proj.weight.input_scale"); ok {
				t.Fatal("irregular activation scales were stacked")
			}
			if _, marked := bank.Metadata["activation_quant"]; marked {
				t.Fatal("irregular activation bank retained marker")
			}
		})
	}
}

func TestPlanPrequantizedModelOptExpertBankRejectsIncompleteScale(t *testing.T) {
	inv := newInventory(sourceModelConfig{Architectures: []string{"FlintForCausalLM"}}, map[string]string{
		"model.layers.2.mlp.experts.0.gate_proj.weight":         "U32",
		"model.layers.2.mlp.experts.0.gate_proj.weight_scale":   "U8",
		"model.layers.2.mlp.experts.0.gate_proj.weight_scale_2": "F32",
		"model.layers.2.mlp.experts.1.gate_proj.weight":         "U32",
		"model.layers.2.mlp.experts.1.gate_proj.weight_scale":   "U8",
	})
	global := inv.Tensors["model.layers.2.mlp.experts.0.gate_proj.weight_scale_2"]
	global.Shape = []int32{1}
	inv.Tensors[global.Name] = global

	_, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err == nil || !strings.Contains(err.Error(), "model.layers.2.mlp.experts") {
		t.Fatalf("Plan() error = %v, want named incomplete expert bank", err)
	}
}

func TestPlanPrequantizedModelOptMixedPrecision(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"fp4.weight":         "U8",
		"fp4.weight_scale":   "F8_E4M3",
		"fp4.weight_scale_2": "F32",
		"fp8.weight":         "F8_E4M3",
		"fp8.weight_scale":   "U8",
	})
	classification, err := Classify(inv, "")
	if err != nil || classification.Kind != SourcePrequantized || classification.Quantize != "" {
		t.Fatalf("mixed ModelOpt classification = %+v, %v", classification, err)
	}

	specs, err := Plan(inv, classification, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 2 {
		t.Fatalf("got %d specs %v, want two fused weights", len(specs), specNames(specs))
	}
	fp4, _ := specByName(specs, "fp4.weight")
	if fp4.Metadata["quant_type"] != "nvfp4" {
		t.Errorf("FP4 metadata = %v", fp4.Metadata)
	}
	fp8, _ := specByName(specs, "fp8.weight")
	if fp8.Metadata["quant_type"] != "mxfp8" || fp8.Metadata["group_size"] != "32" {
		t.Errorf("FP8 metadata = %v", fp8.Metadata)
	}
	weight, _ := inputByOutput(fp8, "fp8.weight")
	scale, _ := inputByOutput(fp8, "fp8.weight.scale")
	if weight.Transform != TransformRepackFP8 || weight.OutDtype != "U32" || !slices.Equal(weight.OutShape, []int32{128, 32}) || scale.Transform != TransformNone || scale.OutDtype != "" {
		t.Errorf("FP8 weight must pack into U32 and exponent scale must keep source bytes: weight=%+v scale=%+v", weight, scale)
	}
	if q := detectPrequantizedQuantization(inv); q != "" {
		t.Errorf("mixed precision classification = %q, want no single file type", q)
	}
}

func TestClassifyModelOptMXFP8WithoutNVFP4(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight":       "F8_E4M3",
		"l.weight_scale": "U8",
	})
	classification, err := Classify(inv, "")
	if err != nil || classification.Kind != SourcePrequantized || classification.Quantize != "mxfp8" {
		t.Fatalf("ModelOpt MXFP8 classification = %+v, %v", classification, err)
	}
	specs, err := Plan(inv, classification, defaultQuantPolicy{})
	if err != nil || len(specs) != 1 || specs[0].Metadata["quant_type"] != "mxfp8" {
		t.Fatalf("ModelOpt MXFP8 plan = %+v, %v", specs, err)
	}
}

func TestPlanPrequantizedModelOptPackedNVFP4(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight":         "U32",
		"l.weight_scale":   "F8_E4M3",
		"l.weight_scale_2": "F32",
	})

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("got %d specs %v, want one fused weight", len(specs), specNames(specs))
	}
	weight, ok := inputByOutput(specs[0], "l.weight")
	if !ok || weight.Transform != TransformNone || weight.OutDtype != "" || len(weight.OutShape) != 0 {
		t.Errorf("already-packed U32 weight must keep its source shape: %+v ok=%v", weight, ok)
	}
	if specs[0].Metadata["quant_type"] != "nvfp4" {
		t.Errorf("quant_type = %q, want nvfp4", specs[0].Metadata["quant_type"])
	}
}

func TestPlanPrequantizedModelOptActivationScaleFollowsDeclaredAlgorithm(t *testing.T) {
	layers := func(algo string) map[string]modelOptLayer {
		return map[string]modelOptLayer{"l": {QuantAlgo: algo}}
	}
	for _, tc := range []struct {
		name     string
		modelOpt modelOptQuantization
		keep     bool
	}{
		{"nvfp4", modelOptQuantization{QuantAlgo: "NVFP4"}, true},
		{"mixed nvfp4 layer", modelOptQuantization{QuantAlgo: "MIXED_PRECISION", QuantizedLayers: layers("NVFP4")}, true},
		{"w4a8 fp8 activations", modelOptQuantization{QuantAlgo: "W4A8_NVFP4_FP8"}, false},
		{"mixed w4a8 layer", modelOptQuantization{QuantAlgo: "MIXED_PRECISION", QuantizedLayers: layers("W4A8_NVFP4_FP8")}, false},
		{"undeclared", modelOptQuantization{}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inv := newInventory(sourceModelConfig{}, map[string]string{
				"l.weight":         "U8",
				"l.weight_scale":   "F8_E4M3",
				"l.weight_scale_2": "F32",
				"l.input_scale":    "F32",
			})
			inv.ModelOpt = tc.modelOpt
			for _, name := range []string{"l.weight_scale_2", "l.input_scale"} {
				scale := inv.Tensors[name]
				scale.Shape = nil
				inv.Tensors[name] = scale
			}

			specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
			if err != nil {
				t.Fatalf("Plan() error = %v", err)
			}
			if len(specs) != 1 {
				t.Fatalf("got %d specs %v, want 1 (activation scales must not become blobs)", len(specs), specNames(specs))
			}
			w := specs[0]
			activation, ok := inputByOutput(w, "l.weight.input_scale")
			if !tc.keep {
				if ok || len(w.Tensors) != 3 || w.Metadata["activation_quant"] != "" {
					t.Errorf("fused tensors = %v metadata = %v, want weight-only", w.Tensors, w.Metadata)
				}
				return
			}
			if !ok || sourceName(activation) != "l.input_scale" || activation.Transform != TransformScalarF32 || len(activation.Sources) != 1 {
				t.Errorf("input_scale = %+v ok=%v, want unchanged scalar F32 companion", activation, ok)
			}
			if len(w.Tensors) != 4 {
				t.Errorf("fused tensors = %v, want weight, block scale, global scale and input scale", w.Tensors)
			}
			if w.Metadata["activation_quant"] != "nvfp4" {
				t.Errorf("activation_quant = %q, want nvfp4", w.Metadata["activation_quant"])
			}
		})
	}
}

func TestPlanFloatLeavesInputScaleUnchanged(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight":      "BF16",
		"l.input_scale": "F32",
	})
	scale := inv.Tensors["l.input_scale"]
	scale.Shape = nil
	inv.Tensors[scale.Name] = scale

	specs, err := Plan(inv, Classification{Kind: SourceFloat}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 2 {
		t.Fatalf("got %d specs %v, want separate weight and input scale", len(specs), specNames(specs))
	}
	for _, name := range []string{"l.weight", "l.input_scale"} {
		spec, ok := specByName(specs, name)
		if !ok || len(spec.Tensors) != 1 || sourceName(spec.Tensors[0]) != name || spec.Tensors[0].Transform != TransformNone {
			t.Errorf("%s = %+v ok=%v, want unchanged standalone tensor", name, spec, ok)
		}
		if _, marked := spec.Metadata["activation_quant"]; marked {
			t.Errorf("%s unexpectedly has activation_quant marker", name)
		}
	}
}

func TestPlanPrequantizedCompressedNVFP4(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight_packed":       "U8",
		"l.weight_scale":        "F8_E4M3",
		"l.weight_global_scale": "F32",
		"l.input_global_scale":  "F32",
		"l.input_scale":         "F32",
	})
	for _, name := range []string{"l.weight_global_scale", "l.input_global_scale", "l.input_scale"} {
		scale := inv.Tensors[name]
		scale.Shape = nil
		inv.Tensors[name] = scale
	}

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("got %d specs %v, want 1 (a non-FP4 .input_scale must not become a blob)", len(specs), specNames(specs))
	}
	w := specs[0]
	if w.Name != "l.weight" {
		t.Fatalf("blob name = %q, want l.weight", w.Name)
	}

	weightIn, _ := inputByOutput(w, "l.weight")
	if sourceName(weightIn) != "l.weight_packed" || weightIn.Transform != TransformRepackFP4 {
		t.Errorf("weight input = %+v, want source l.weight_packed repacked", weightIn)
	}
	globalIn, ok := inputByOutput(w, "l.weight.global_scale")
	if !ok || globalIn.Transform != TransformReciprocalF32 {
		t.Errorf("global_scale input = %+v ok=%v, want reciprocal_f32", globalIn, ok)
	}
	activation, ok := inputByOutput(w, "l.weight.input_scale")
	if !ok || sourceName(activation) != "l.input_global_scale" || activation.Transform != TransformReciprocalF32 || len(activation.Sources) != 1 {
		t.Errorf("input_scale = %+v ok=%v, want input_global_scale inverted", activation, ok)
	}
	if len(w.Tensors) != 4 {
		t.Errorf("fused tensors = %v, want weight, block scale, global scale and input scale", w.Tensors)
	}
	if w.Metadata["quant_type"] != "nvfp4" || w.Metadata["group_size"] != "16" || w.Metadata["activation_quant"] != "nvfp4" {
		t.Errorf("metadata = %v, want quant_type=nvfp4 group_size=16 activation_quant=nvfp4", w.Metadata)
	}
}

// A weight-only compressed-tensors export imports exactly as it did before.
func TestPlanPrequantizedCompressedNVFP4WeightOnly(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight_packed":       "U8",
		"l.weight_scale":        "F8_E4M3",
		"l.weight_global_scale": "F32",
	})
	scale := inv.Tensors["l.weight_global_scale"]
	scale.Shape = nil
	inv.Tensors[scale.Name] = scale

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 || len(specs[0].Tensors) != 3 {
		t.Fatalf("specs = %v, want one blob of weight, block scale and global scale", specNames(specs))
	}
	if _, marked := specs[0].Metadata["activation_quant"]; marked {
		t.Error("weight-only export must not set activation_quant")
	}
}

func TestPlanPrequantizedCompressedNVFP4ActivationEdgeCases(t *testing.T) {
	for _, tc := range []struct {
		name        string
		weightShape []int32
		inputShape  []int32
		dropGlobal  bool
		wantKept    bool
	}{
		{name: "expert bank", weightShape: []int32{2, 16, 2}, inputShape: []int32{2}, wantKept: true},
		// A bank's input is one tensor, so one shared global scale is calibrated.
		{name: "shared scalar for expert bank", weightShape: []int32{2, 16, 2}, inputShape: []int32{1}, wantKept: true},
		{name: "per-expert trailing dim", weightShape: []int32{2, 16, 2}, inputShape: []int32{2, 1}},
		{name: "partial bank", weightShape: []int32{3, 16, 2}, inputShape: []int32{2}},
		{name: "missing weight global", weightShape: []int32{16, 8}, inputShape: []int32{1}, dropGlobal: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tensors := map[string]string{
				"l.weight_packed":      "U32",
				"l.weight_scale":       "U8",
				"l.input_global_scale": "F32",
			}
			if !tc.dropGlobal {
				tensors["l.weight_global_scale"] = "F32"
			}
			inv := newInventory(sourceModelConfig{}, tensors)
			for name, tensor := range inv.Tensors {
				switch name {
				case "l.weight_packed":
					tensor.Shape = tc.weightShape
				case "l.input_global_scale":
					tensor.Shape = tc.inputShape
				default:
					tensor.Shape = []int32{1}
				}
				inv.Tensors[name] = tensor
			}

			specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
			if err != nil {
				t.Fatalf("Plan() error = %v", err)
			}
			if len(specs) != 1 {
				t.Fatalf("specs = %v, want one blob", specNames(specs))
			}
			blob := specs[0]
			activation, kept := inputByOutput(blob, "l.weight.input_scale")
			_, marked := blob.Metadata["activation_quant"]
			if tc.wantKept {
				if !kept || activation.Transform != TransformReciprocalF32 || !slices.Equal(activation.Sources[0].Shape, tc.inputShape) {
					t.Fatalf("activation = %+v ok=%v, want inverted %v", activation, kept, tc.inputShape)
				}
				if !marked {
					t.Fatal("kept activation did not mark the blob")
				}
				return
			}
			if kept || marked {
				t.Fatalf("activation kept=%v marked=%v, want the scale consumed but unused", kept, marked)
			}
			wantTensors := 3
			if tc.dropGlobal {
				wantTensors = 2
			}
			if len(blob.Tensors) != wantTensors {
				t.Errorf("fused tensors = %v, want %d", blob.Tensors, wantTensors)
			}
		})
	}
}

func TestPlanPrequantizedModelOptDropsNonScalarActivationScale(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.weight":         "U32",
		"l.weight_scale":   "U8",
		"l.weight_scale_2": "F32",
		"l.input_scale":    "F32",
	})
	for _, name := range []string{"l.weight_scale_2", "l.input_scale"} {
		scale := inv.Tensors[name]
		scale.Shape = []int32{128}
		inv.Tensors[name] = scale
	}

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	w, ok := specByName(specs, "l.weight")
	if !ok {
		t.Fatal("missing l.weight blob")
	}
	scale, ok := inputByOutput(w, "l.weight.global_scale")
	if !ok || scale.Transform != TransformF32 || !slices.Equal(scale.Sources[0].Shape, []int32{128}) {
		t.Errorf("global scale = %+v ok=%v, want F32 expert scale bank", scale, ok)
	}
	if _, ok := inputByOutput(w, "l.weight.input_scale"); ok {
		t.Error("non-scalar activation scale must be consumed and dropped")
	}
	if len(specs) != 1 || len(w.Tensors) != 3 {
		t.Errorf("specs = %v, want fused weight, block scale and global scale only", specs)
	}
	if _, marked := w.Metadata["activation_quant"]; marked {
		t.Error("non-scalar activation bank must not set activation_quant")
	}
}

func TestPlanPrequantizedRetainsKVCacheScales(t *testing.T) {
	inv := newInventory(sourceModelConfig{}, map[string]string{
		"l.k_proj.weight":       "U8",
		"l.k_proj.weight_scale": "F8_E4M3",
		"l.k_proj.k_scale":      "F32",
		"l.v_proj.weight":       "U8",
		"l.v_proj.weight_scale": "F8_E4M3",
		"l.v_proj.v_scale":      "F32",
	})

	specs, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	for _, name := range []string{"l.k_proj.k_scale", "l.v_proj.v_scale"} {
		spec, ok := specByName(specs, name)
		if !ok || len(spec.Tensors) != 1 || sourceName(spec.Tensors[0]) != name {
			t.Errorf("%s = %+v ok=%v, want unchanged standalone tensor", name, spec, ok)
		}
	}
}
