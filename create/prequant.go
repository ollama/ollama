package create

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx/quant"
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
		scaleDtypes:      []string{"U8", "F32"},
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
	names := sortedTensorNames(inv)
	for _, name := range names {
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

	// The standard MLP expert namespace accepts a bank per projection.
	// Other namespaces, such as ".moe.experts", can require indexed tensors.
	expertGroups := make(map[string][]SourceTensor)
	for _, name := range names {
		if group, ok := perExpertGroup(name); ok && strings.HasSuffix(group, ".mlp.experts") {
			expertGroups[group] = append(expertGroups[group], inv.Tensors[name])
		}
	}
	var specs []BlobSpec
	for _, group := range sortedKeys(expertGroups) {
		experts := expertGroups[group]
		nvfp4, floating, recognized := 0, 0, 0
		for _, weight := range experts {
			if spec, ok := fused[weight.Name]; ok {
				recognized++
				// Unlike MLX's ".scales", ModelOpt matches ".weight_scale".
				if spec.Metadata["quant_type"] == "nvfp4" && inv.Has(weight.Name+"_scale") {
					nvfp4++
				}
			} else if matchesDtype(weight.Dtype, []string{"BF16", "F16", "F32"}) {
				floating++
				recognized++
			}
		}
		if nvfp4 != len(experts) && floating != len(experts) {
			if nvfp4 != 0 && recognized != len(experts) {
				return nil, fmt.Errorf("prequantized expert group %s is missing weight scales", group)
			}
			// A single stacked blob has common quantization metadata.
			// Keep mixed-format experts in their existing per-tensor blobs.
			continue
		}
		var groupSpecs []BlobSpec
		var err error
		if nvfp4 == 0 {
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

	for _, name := range names {
		if consumed[name] {
			continue
		}
		if spec, ok := fused[name]; ok {
			specs = append(specs, spec)
			continue
		}
		t := inv.Tensors[name]
		// Neither half of a ModelOpt FP8 pair can pass through as a dense tensor.
		if inv.Config.QuantizationConfig.QuantMethod == "modelopt" {
			if strings.HasSuffix(name, ".weight") && isE4M3Dtype(t.Dtype) ||
				strings.HasSuffix(name, ".weight_scale") && scalarF32(t) {
				return nil, fmt.Errorf("unmatched ModelOpt FP8 tensor %s", name)
			}
		}
		specs = append(specs, BlobSpec{Name: name, Tensors: []TensorSpec{{Name: name, Sources: []SourceTensor{t}}}})
	}
	return specs, nil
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
			// ModelOpt exports a scalar as either [] or [1]. Both have
			// the same four F32 bytes in the stacked global-scale vector.
			scalar := len(g.Shape) == 0 || slices.Equal(g.Shape, []int32{1})
			if (!scaleIsU8 && !scaleIsFP8) || len(s.Shape) != 2 || g.Dtype != "F32" || !scalar ||
				(index > 0 && (s.Dtype != scaleSources[0].Dtype || !slices.Equal(s.Shape, scaleSources[0].Shape))) {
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

func scalarF32(s SourceTensor) bool {
	return strings.EqualFold(s.Dtype, "F32") && (len(s.Shape) == 0 || slices.Equal(s.Shape, []int32{1}))
}

// matchPrequant returns the fused blob for a weight tensor if it matches a
// prequantized producer, along with the source names it consumes. It returns
// ok=false when name is not a prequantized weight (a companion or a plain
// tensor).
func matchPrequant(name string, inv Inventory) (BlobSpec, []string, bool) {
	if isInkling2Architecture(inv.Config.Architecture()) {
		if spec, ok := inkling2ExpertBank(name, inv); ok {
			return spec, []string{name + "_scale"}, true
		}
		if spec, consumed, ok := inkling2Int8Blob(name, inv); ok {
			return spec, consumed, true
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

		metadata := prequantMetadata(inv, p.forceQuantType, p.defaultGroupSize)
		scaleTensor := TensorSpec{Name: outWeight + ".scale"}
		if p.forceQuantType == "mxfp8" && strings.EqualFold(scale.Dtype, "F32") {
			// ModelOpt's per-tensor FP8 uses one global multiplier. Supply
			// identity MXFP8 groups without rounding the E4M3 weights again.
			groupSize, _, _ := quant.Params(p.forceQuantType)
			shape := weight.Shape
			if inv.Config.QuantizationConfig.QuantMethod != "modelopt" || !scalarF32(scale) || inv.Has(base+".weight_scale_2") ||
				len(shape) != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[1]%int32(groupSize) != 0 {
				continue
			}
			if input, ok := inv.Tensors[base+".input_scale"]; ok && !scalarF32(input) {
				continue
			}
			if input, ok := inv.Tensors[base+".input_global_scale"]; ok && !scalarF32(input) {
				continue
			}
			p.globalSuffix = p.scaleSuffix
			p.ignoreSuffixes = []string{".input_scale", ".input_global_scale"}
			scaleTensor.Transform, scaleTensor.OutDtype = TransformUnitE8M0, "U8"
			scaleTensor.OutShape = []int32{shape[0], shape[1] / int32(groupSize)}
			metadata["group_size"] = strconv.Itoa(groupSize)
		} else {
			scaleTensor.Sources = []SourceTensor{scale}
			if p.scaleRelabelU8 && isE4M3Dtype(scale.Dtype) {
				scaleTensor.Transform = TransformRelabelU8
				scaleTensor.OutDtype = "U8"
			}
			consumed = append(consumed, scaleSrc)
		}
		tensors = append(tensors, scaleTensor)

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
				} else if scaleTensor.Transform == TransformUnitE8M0 {
					global.Transform = transformFP8Multiplier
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

		return BlobSpec{Name: outWeight, Tensors: tensors, Metadata: metadata}, consumed, true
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
func prequantMetadata(inv Inventory, quantType, defaultGroupSize string) map[string]string {
	md := make(map[string]string)
	for k, v := range inv.Config.QuantMetadata() {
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
