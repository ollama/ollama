package create

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// prequantPattern describes how one producer packs an already-quantized weight
// and its scale companions into safetensors files, and how to fuse them into
// the single blob our loader reads. Producers differ only in tensor names and a
// few per-field transforms; expressing them as table rows keeps those
// differences visible and prevents the per-producer drift the old separate code
// paths suffered (for example the global scale being stored as-is by one
// producer and inverted by another).
//
// All suffixes are relative to the base — the source weight name minus its
// weight suffix. The fused blob is always named "<base>.weight", with
// companions "<base>.weight.scale", ".bias", and ".global_scale".
type prequantPattern struct {
	name string

	weightSuffix string   // source suffix identifying the weight (".weight" or ".weight_packed")
	weightDtypes []string // accepted source dtypes; empty accepts any dtype
	scaleDtypes  []string // accepted scale dtypes; empty accepts any dtype
	repackWeight bool     // reinterpret four one-byte weight values as one U32 word

	scaleSuffix    string // required per-block / affine scale companion
	scaleRelabelU8 bool   // relabel an F8_E4M3 scale as U8 for the loader

	biasSuffix string // optional bias / zero-point companion ("" if none)

	globalSuffix     string // optional global-scale companion ("" if none)
	globalReciprocal bool   // producer stores the weight global scale inverted

	ignoreSuffixes []string // activation scales unused by weight-only inference

	forceQuantType   string // override the blob's quant_type metadata
	defaultGroupSize string // set group_size metadata only when the config did not
}

// prequantPatterns is consulted in order; the first whose weight suffix matches
// and whose required scale companion is present wins. MLX and ModelOpt both use
// a ".weight" weight, but their scale companions (".scales" vs ".weight_scale")
// are mutually exclusive, so the order between them does not matter.
var prequantPatterns = []prequantPattern{
	{
		name:         "mlx",
		weightSuffix: ".weight",
		scaleSuffix:  ".scales",
		biasSuffix:   ".biases",
	},
	{
		name:             "compressed-tensors-nvfp4",
		weightSuffix:     ".weight_packed",
		repackWeight:     true,
		scaleSuffix:      ".weight_scale",
		scaleRelabelU8:   true,
		globalSuffix:     ".weight_global_scale",
		globalReciprocal: true,
		ignoreSuffixes:   []string{".input_scale", ".input_global_scale"},
		forceQuantType:   "nvfp4",
		defaultGroupSize: "16",
	},
	{
		name:             "modelopt-mxfp8",
		weightSuffix:     ".weight",
		weightDtypes:     []string{"F8_E4M3", "F8_E4M3FN"},
		repackWeight:     true,
		scaleSuffix:      ".weight_scale",
		scaleDtypes:      []string{"U8"},
		forceQuantType:   "mxfp8",
		defaultGroupSize: "32",
	},
	{
		name:           "modelopt-nvfp4",
		weightSuffix:   ".weight",
		weightDtypes:   []string{"U8", "U32"},
		repackWeight:   true,
		scaleSuffix:    ".weight_scale",
		scaleRelabelU8: true,
		globalSuffix:   ".weight_scale_2",
		ignoreSuffixes: []string{".input_scale", ".input_global_scale"},
		forceQuantType: "nvfp4",
	},
}

// planPrequantized plans an already-quantized source: each weight is fused with
// its scale companions into one blob, companions are not emitted on their own,
// and any remaining tensors (norms, embeddings) pass through at source
// precision.
func planPrequantized(inv Inventory) ([]BlobSpec, error) {
	fused := make(map[string]BlobSpec)
	consumed := make(map[string]bool)
	for _, name := range sortedTensorNames(inv) {
		spec, sources, ok := matchPrequant(name, inv)
		if !ok {
			continue
		}
		fused[name] = spec
		for _, s := range sources {
			consumed[s] = true
		}
	}
	if slices.Contains(inv.Config.Architectures, "FlintForCausalLM") {
		const embedding = "model.embed_tokens.weight"
		if spec, ok := fused[embedding]; ok && spec.Metadata["quant_type"] == "int4" {
			var config struct {
				MLXExport struct {
					EmbeddingBits int `json:"embedding_bits"`
				} `json:"mlx_export"`
			}
			if err := json.Unmarshal(inv.RawConfig, &config); err != nil {
				return nil, fmt.Errorf("Flint embedding quantization: %w", err)
			}
			// The packed embedding has the same shape at INT8/group64 as at
			// INT4/group128; only the publisher's export metadata identifies it.
			bits := config.MLXExport.EmbeddingBits
			if bits != 4 && bits != 8 {
				return nil, fmt.Errorf("Flint embedding quantization: unsupported mlx_export.embedding_bits %d", bits)
			}
			if bits == 8 {
				spec.Metadata["quant_type"] = "int8"
			}
			fused[embedding] = spec
		}
	}

	// Model Optimizer keeps Flint's publisher-native per-expert tensor names.
	// As with float imports, the Ollama artifact needs one bank per projection.
	// Stack its packed words and calibrated scales without requantizing them.
	expertGroups := make(map[string][]SourceTensor)
	if slices.Contains(inv.Config.Architectures, "FlintForCausalLM") {
		for _, name := range sortedTensorNames(inv) {
			if group, ok := perExpertGroup(name); ok && strings.HasSuffix(name, ".weight") {
				expertGroups[group] = append(expertGroups[group], inv.Tensors[name])
			}
		}
	}
	var specs []BlobSpec
	for _, group := range sortedKeys(expertGroups) {
		experts := expertGroups[group]
		quantized := 0
		for _, weight := range experts {
			if _, ok := fused[weight.Name]; ok {
				quantized++
			}
		}
		if quantized != 0 && quantized != len(experts) {
			return nil, fmt.Errorf("prequantized expert group %s has %d of %d projections with scales", group, quantized, len(experts))
		}
		var groupSpecs []BlobSpec
		var err error
		if quantized == 0 {
			groupSpecs, err = planExpertGroup(group, experts, "", defaultQuantPolicy{})
		} else {
			groupSpecs, err = planPrequantExpertGroup(group, experts, fused)
		}
		if err != nil {
			return nil, err
		}
		specs = append(specs, groupSpecs...)
		for _, weight := range experts {
			consumed[weight.Name] = true
		}
	}

	for _, name := range sortedTensorNames(inv) {
		if consumed[name] {
			continue
		}
		if spec, ok := fused[name]; ok {
			specs = append(specs, spec)
			continue
		}
		t := inv.Tensors[name]
		specs = append(specs, BlobSpec{Name: name, Tensors: []TensorSpec{{Name: name, Sources: []SourceTensor{t}}}})
	}
	if inv.Config.ModelType == "nemotron_h_puzzle" || inv.Config.LLMConfig.ModelType == "nemotron_h_puzzle" {
		return stackPrequantExperts(specs)
	}
	return specs, nil
}

func stackPrequantExperts(specs []BlobSpec) ([]BlobSpec, error) {
	groups := make(map[string]map[string]map[int]BlobSpec)
	var plain []BlobSpec
	for _, spec := range specs {
		group, ok := perExpertGroup(spec.Name)
		if !ok || !strings.HasSuffix(spec.Name, ".weight") {
			plain = append(plain, spec)
			continue
		}
		index, projection, err := parseExpertTensor(group, spec.Name)
		if err != nil {
			return nil, err
		}
		if groups[group] == nil {
			groups[group] = make(map[string]map[int]BlobSpec)
		}
		if groups[group][projection] == nil {
			groups[group][projection] = make(map[int]BlobSpec)
		}
		if _, exists := groups[group][projection][index]; exists {
			return nil, fmt.Errorf("expert group %s projection %s has duplicate expert index %d", group, projection, index)
		}
		groups[group][projection][index] = spec
	}
	for _, group := range sortedKeys(groups) {
		projections := groups[group]
		count, err := validateExpertProjections(group, projections)
		if err != nil {
			return nil, err
		}
		for _, projection := range sortedKeys(projections) {
			stacked, err := stackPrequantProjection(group+"."+projection+".weight", projections[projection], count)
			if err != nil {
				return nil, err
			}
			plain = append(plain, stacked)
		}
	}
	return plain, nil
}

// Each projection has one quantization format. Keeping its companions in the
// same blob preserves that metadata when other projections use different formats.
func stackPrequantProjection(name string, experts map[int]BlobSpec, count int) (BlobSpec, error) {
	base := experts[0]
	stacked := BlobSpec{Name: name, Metadata: base.Metadata}
	for i := range count {
		if !maps.Equal(experts[i].Metadata, base.Metadata) || len(experts[i].Tensors) != len(base.Tensors) {
			return BlobSpec{}, fmt.Errorf("expert projection %s has inconsistent quantization or companions at index %d", name, i)
		}
	}
	for j, tensor := range base.Tensors {
		suffix := strings.TrimPrefix(tensor.Name, base.Name)
		sources := make([]SourceTensor, count)
		for i := range count {
			other := experts[i].Tensors[j]
			if other.Name != experts[i].Name+suffix || len(other.Sources) != 1 ||
				other.Transform != tensor.Transform || other.OutDtype != tensor.OutDtype ||
				!slices.Equal(other.OutShape, tensor.OutShape) ||
				other.Sources[0].Dtype != tensor.Sources[0].Dtype ||
				!slices.Equal(other.Sources[0].Shape, tensor.Sources[0].Shape) {
				return BlobSpec{}, fmt.Errorf("expert projection %s%s has mismatched layout at index %d", name, suffix, i)
			}
			sources[i] = other.Sources[0]
		}
		dtype, shape := tensor.OutDtype, tensor.OutShape
		if dtype == "" {
			dtype = sources[0].Dtype
		}
		if shape == nil {
			shape = sources[0].Shape
		}
		stacked.Tensors = append(stacked.Tensors, TensorSpec{
			Name: name + suffix, Sources: sources,
			Transform: TransformStackExperts, SourceTransform: tensor.Transform,
			OutDtype: dtype, OutShape: append([]int32{int32(count)}, shape...),
		})
	}
	return stacked, nil
}

func planPrequantExpertGroup(group string, weights []SourceTensor, fused map[string]BlobSpec) ([]BlobSpec, error) {
	// The float importer's expert planner validates contiguous indices. Stacking
	// copies the source bytes, so the output dtype and shape also perform the
	// header-only U8 weight repack and FP8 scale relabeling.
	specs, err := planExpertGroup(group, weights, "", defaultQuantPolicy{})
	if err != nil {
		return nil, err
	}
	bank := &specs[0]
	weightsByProjection := bank.Tensors
	bank.Tensors = nil
	for _, packed := range weightsByProjection {
		count := len(packed.Sources)
		scaleSources := make([]SourceTensor, count)
		globalSources := make([]SourceTensor, count)
		for index, weight := range packed.Sources {
			part, ok := fused[weight.Name]
			if !ok || part.Metadata["quant_type"] != "nvfp4" || len(part.Tensors) != 3 ||
				len(weight.Shape) != 2 {
				return nil, fmt.Errorf("prequantized expert %s has unsupported NVFP4 layout", weight.Name)
			}
			wordShape := weight.Shape
			normalized := part.Tensors[0]
			switch weight.Dtype {
			case "U32":
				if normalized.Transform != TransformNone {
					return nil, fmt.Errorf("prequantized expert %s has unsupported NVFP4 weight transform", weight.Name)
				}
			case "U8":
				if normalized.Transform != TransformRepackFP4 || normalized.OutDtype != "U32" ||
					len(normalized.OutShape) != 2 || weight.Shape[1]%4 != 0 {
					return nil, fmt.Errorf("prequantized expert %s has unsupported NVFP4 weight transform", weight.Name)
				}
				wordShape = normalized.OutShape
			default:
				return nil, fmt.Errorf("prequantized expert %s has unsupported NVFP4 weight dtype %s", weight.Name, weight.Dtype)
			}
			if index == 0 {
				packed.OutDtype = "U32"
				packed.OutShape = append([]int32{int32(count)}, wordShape...)
			} else if !slices.Equal(wordShape, packed.OutShape[1:]) {
				return nil, fmt.Errorf("prequantized expert %s differs from the NVFP4 bank layout", weight.Name)
			}
			scale, global := part.Tensors[1], part.Tensors[2]
			if scale.Name != weight.Name+".scale" || global.Name != weight.Name+".global_scale" ||
				len(scale.Sources) != 1 || len(global.Sources) != 1 ||
				global.Transform != TransformScalarF32 {
				return nil, fmt.Errorf("prequantized expert %s has unsupported NVFP4 companions", weight.Name)
			}
			s, g := scale.Sources[0], global.Sources[0]
			scaleIsU8 := s.Dtype == "U8" && scale.Transform == TransformNone
			scaleIsFP8 := isE4M3Dtype(s.Dtype) && scale.Transform == TransformRelabelU8 && scale.OutDtype == "U8"
			if (!scaleIsU8 && !scaleIsFP8) || len(s.Shape) != 2 || g.Dtype != "F32" || !slices.Equal(g.Shape, []int32{1}) ||
				(index > 0 && (s.Dtype != scaleSources[0].Dtype || !slices.Equal(s.Shape, scaleSources[0].Shape) || !slices.Equal(g.Shape, globalSources[0].Shape))) {
				return nil, fmt.Errorf("prequantized expert %s differs from the NVFP4 bank layout", weight.Name)
			}
			if bank.Metadata != nil && !maps.Equal(bank.Metadata, part.Metadata) {
				return nil, fmt.Errorf("prequantized expert %s has different quantization metadata", weight.Name)
			}
			bank.Metadata = part.Metadata
			scaleSources[index], globalSources[index] = s, g
		}
		bank.Tensors = append(bank.Tensors, packed,
			TensorSpec{Name: packed.Name + ".scale", Sources: scaleSources, Transform: TransformStackExperts, OutDtype: "U8", OutShape: append([]int32{int32(count)}, scaleSources[0].Shape...)},
			TensorSpec{Name: packed.Name + ".global_scale", Sources: globalSources, Transform: TransformStackExperts, OutDtype: "F32", OutShape: []int32{int32(count)}},
		)
	}
	return specs, nil
}

// matchPrequant returns the fused blob for a weight tensor if it matches a
// prequantized producer, along with the source names it consumes. It returns
// ok=false when name is not a prequantized weight (a companion or a plain
// tensor).
func matchPrequant(name string, inv Inventory) (BlobSpec, []string, bool) {
	if inv.Config.Architecture() == inkling2Architecture {
		if spec, ok := inkling2ExpertBank(name, inv); ok {
			return spec, []string{name + "_scale"}, true
		}
	}
	for _, p := range prequantPatterns {
		base, ok := strings.CutSuffix(name, p.weightSuffix)
		if !ok {
			continue
		}
		scaleSrc := base + p.scaleSuffix
		if !inv.Has(scaleSrc) {
			continue
		}
		weight := inv.Tensors[name]
		scale := inv.Tensors[scaleSrc]
		if !matchesDtype(weight.Dtype, p.weightDtypes) || !matchesDtype(scale.Dtype, p.scaleDtypes) {
			continue
		}

		outWeight := base + ".weight"
		var tensors []TensorSpec
		var consumed []string

		weightTensor := TensorSpec{Name: outWeight, Sources: []SourceTensor{weight}}
		if p.repackWeight && len(weight.Shape) == 2 && (strings.EqualFold(weight.Dtype, "U8") || isE4M3Dtype(weight.Dtype)) {
			weightTensor.Transform = TransformRepackFP4
			if isE4M3Dtype(weight.Dtype) {
				weightTensor.Transform = TransformRepackFP8
			}
			weightTensor.OutDtype = "U32"
			weightTensor.OutShape = []int32{weight.Shape[0], weight.Shape[1] / 4}
		}
		tensors = append(tensors, weightTensor)

		scaleTensor := TensorSpec{Name: outWeight + ".scale", Sources: []SourceTensor{scale}}
		if p.scaleRelabelU8 && isE4M3Dtype(scale.Dtype) {
			scaleTensor.Transform = TransformRelabelU8
			scaleTensor.OutDtype = "U8"
		}
		tensors = append(tensors, scaleTensor)
		consumed = append(consumed, scaleSrc)

		if p.biasSuffix != "" {
			if biasSrc := base + p.biasSuffix; inv.Has(biasSrc) {
				tensors = append(tensors, TensorSpec{Name: outWeight + ".bias", Sources: []SourceTensor{inv.Tensors[biasSrc]}})
				consumed = append(consumed, biasSrc)
			}
		}

		if p.globalSuffix != "" {
			if gSrc := base + p.globalSuffix; inv.Has(gSrc) {
				globalSource := inv.Tensors[gSrc]
				global := TensorSpec{Name: outWeight + ".global_scale", Sources: []SourceTensor{globalSource}, Transform: f32ScaleTransform(globalSource)}
				if p.globalReciprocal {
					global.Transform = TransformReciprocalF32
				}
				tensors = append(tensors, global)
				consumed = append(consumed, gSrc)
			}
		}

		for _, suffix := range p.ignoreSuffixes {
			if source := base + suffix; inv.Has(source) {
				consumed = append(consumed, source)
			}
		}

		return BlobSpec{Name: outWeight, Tensors: tensors, Metadata: prequantMetadata(inv, name, p.forceQuantType, p.defaultGroupSize)}, consumed, true
	}
	return BlobSpec{}, nil, false
}

func f32ScaleTransform(t SourceTensor) Transform {
	for _, dim := range t.Shape {
		if dim != 1 {
			return TransformF32
		}
	}
	return TransformScalarF32
}

func matchesDtype(dtype string, allowed []string) bool {
	if len(allowed) == 0 {
		return true
	}
	for _, want := range allowed {
		if strings.EqualFold(dtype, want) {
			return true
		}
	}
	return false
}

// prequantMetadata builds the fused blob's metadata: the source config's quant
// metadata, with the pattern's quant_type override and group_size default
// applied. Returns nil when there is nothing to record.
func prequantMetadata(inv Inventory, tensorName, quantType, defaultGroupSize string) map[string]string {
	md := make(map[string]string)
	for k, v := range inv.Config.QuantMetadata(tensorName) {
		md[k] = v
	}
	if quantType != "" {
		md["quant_type"] = quantType
	}
	if defaultGroupSize != "" {
		if _, ok := md["group_size"]; !ok {
			md["group_size"] = defaultGroupSize
		}
	}
	if len(md) == 0 {
		return nil
	}
	return md
}
