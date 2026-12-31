package create

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx/quant"
)

// Mini loops its middle layers and Small doesn't; both share one tensor layout.
const (
	inkling2MiniArchitecture  = "Inkling2LoopForConditionalGeneration"
	inkling2SmallArchitecture = "Inkling2ForConditionalGeneration"
)

func isInkling2Architecture(arch string) bool {
	return arch == inkling2MiniArchitecture || arch == inkling2SmallArchitecture
}

// Expose Inkling's model_max_length as max_position_embeddings for ollama show.
func inkling2ContextConfig(raw []byte) ([]byte, error) {
	var config map[string]any
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if err := decoder.Decode(&config); err != nil {
		return nil, err
	}
	text, _ := config["text_config"].(map[string]any)
	limit, _ := text["model_max_length"].(json.Number)
	if n, err := limit.Int64(); err != nil || n <= 0 {
		return nil, fmt.Errorf("Inkling 2 requires a positive text_config.model_max_length")
	}
	if existing, ok := text["max_position_embeddings"]; ok {
		if existing != limit {
			return nil, fmt.Errorf("Inkling 2 text_config.max_position_embeddings disagrees with model_max_length")
		}
		return raw, nil
	}
	text["max_position_embeddings"] = limit
	return json.Marshal(config)
}

func inkling2BankQuantization(name string, inv Inventory) (string, error) {
	if !strings.HasSuffix(name, ".experts.w13_weight") && !strings.HasSuffix(name, ".experts.w2_weight") {
		return "", nil
	}
	weight, scale := inv.Tensors[name], inv.Tensors[name+"_scale"]
	var mode string
	switch {
	case strings.EqualFold(weight.Dtype, "U8") && isE4M3Dtype(scale.Dtype):
		mode = "nvfp4"
	case isE4M3Dtype(weight.Dtype) && strings.EqualFold(scale.Dtype, "U8"):
		mode = "mxfp8"
	case weight.Dtype == "U32" && scale.Dtype == "U8":
		// Ollama shards already use words. One scale covers 16 FP4
		// values (two words) or 32 FP8 values (eight words).
		w, s := weight.Shape, scale.Shape
		if len(w) == 3 && len(s) == 3 && slices.Equal(w[:2], s[:2]) && s[2] > 0 {
			switch int64(w[2]) {
			case 2 * int64(s[2]):
				return "nvfp4", nil
			case 8 * int64(s[2]):
				return "mxfp8", nil
			}
		}
		return "", fmt.Errorf("invalid packed Inkling 2 bank %s with shape %v and scales %v", name, w, s)
	default:
		return "", nil
	}
	// Packing the last dimension into U32 words must preserve every byte.
	if len(weight.Shape) != 3 || weight.Shape[2] <= 0 || weight.Shape[2]%4 != 0 {
		return "", fmt.Errorf("packed Inkling2 expert bank %s has invalid shape %v", name, weight.Shape)
	}
	return mode, nil
}

func classifyInkling2Banks(inv Inventory, kind SourceKind) (SourceKind, error) {
	for name := range inv.Tensors {
		mode, err := inkling2BankQuantization(name, inv)
		if err != nil {
			return kind, err
		}
		if mode != "" {
			kind = SourcePrequantized
		}
		if scale, bias := inkling2Int8Fields(name, inv); scale != "" {
			if err := inkling2Int8Attention(name, inv, scale, bias); err != nil {
				return kind, err
			}
			kind = SourcePrequantized
		}
	}
	return kind, nil
}

// inkling2Int8Names are the attention projections an Inkling package may
// carry as int8: its build recipe quantizes exactly these from the
// publisher's BF16 weights (MLX affine, group 64, scales and biases beside
// each weight), and the runtime reads them as is.
var inkling2Int8Names = regexp.MustCompile(`^model\.llm\.layers\.\d+\.attn\.(wq_du\.weight|wr_du\.weight|gate_attn\.weight|attn_sink_proj\.weight|wk_dv\.weight|k_sconv\.weight_proj|wv_dv\.weight|v_sconv\.weight_proj|wo_ud\.weight)$`)

// MLX exports plural field names. Ollama groups the same tensors under
// singular names in one layer. Keep the same blob on a round trip.
func inkling2Int8Fields(name string, inv Inventory) (string, string) {
	if inv.Has(name + ".scales") {
		return name + ".scales", name + ".biases"
	}
	if inv.Has(name+".scale") && inkling2Int8Names.MatchString(name) {
		return name + ".scale", name + ".bias"
	}
	return "", ""
}

// inkling2Int8Attention validates an int8 attention weight: an allowed
// projection packed into U32 words, with BF16 scales and biases per group.
func inkling2Int8Attention(name string, inv Inventory, scale, bias string) error {
	if !inkling2Int8Names.MatchString(name) {
		return fmt.Errorf("Inkling 2 tensor %s has int8 scales, but only the attention projections may be int8", name)
	}
	weight, scales, biases := inv.Tensors[name], inv.Tensors[scale], inv.Tensors[bias]
	groupSize, bits, _ := quant.Params("int8")
	if !strings.EqualFold(weight.Dtype, "U32") || !strings.EqualFold(scales.Dtype, "BF16") || !strings.EqualFold(biases.Dtype, "BF16") ||
		len(weight.Shape) != 2 || len(scales.Shape) != 2 || !slices.Equal(scales.Shape, biases.Shape) ||
		scales.Shape[0] != weight.Shape[0] || int(weight.Shape[1])*32/bits != int(scales.Shape[1])*groupSize {
		return fmt.Errorf("Inkling 2 tensor %s is not int8 with group %d (weight %s %v, scales %s %v, biases %s %v)",
			name, groupSize, weight.Dtype, weight.Shape, scales.Dtype, scales.Shape, biases.Dtype, biases.Shape)
	}
	return nil
}

// inkling2Int8Blob copies an int8 attention weight and its scales and biases
// into one blob under the names the runtime reads.
func inkling2Int8Blob(name string, inv Inventory) (BlobSpec, []string, bool) {
	scale, bias := inkling2Int8Fields(name, inv)
	if scale == "" || inkling2Int8Attention(name, inv, scale, bias) != nil {
		return BlobSpec{}, nil, false
	}
	groupSize, _, _ := quant.Params("int8")
	return BlobSpec{
		Name: name,
		Tensors: []TensorSpec{
			{Name: name, Sources: []SourceTensor{inv.Tensors[name]}},
			{Name: name + ".scale", Sources: []SourceTensor{inv.Tensors[scale]}},
			{Name: name + ".bias", Sources: []SourceTensor{inv.Tensors[bias]}},
		},
		Metadata: map[string]string{"quant_type": "int8", "group_size": strconv.Itoa(groupSize)},
	}, []string{scale, bias}, true
}

// Inkling ships stacked gate/up and down projections. The runtime looks up
// each bank and its scales by their publisher names. Only their headers change.
func inkling2ExpertBank(name string, inv Inventory) (BlobSpec, bool) {
	mode, err := inkling2BankQuantization(name, inv)
	if err != nil || mode == "" {
		return BlobSpec{}, false
	}
	weight, scale := inv.Tensors[name], inv.Tensors[name+"_scale"]
	w := TensorSpec{Name: name, Sources: []SourceTensor{weight}}
	s := TensorSpec{Name: scale.Name, Sources: []SourceTensor{scale}}
	if weight.Dtype != "U32" {
		w.OutDtype = "U32"
		w.OutShape = []int32{weight.Shape[0], weight.Shape[1], weight.Shape[2] / 4}
		w.Transform = TransformRepackFP8
		if mode == "nvfp4" {
			w.Transform = TransformRepackFP4
			s.Transform, s.OutDtype = TransformRelabelU8, "U8"
		}
	}
	groupSize, _, _ := quant.Params(mode)
	return BlobSpec{
		Name:     name,
		Tensors:  []TensorSpec{w, s},
		Metadata: prequantMetadata(inv, mode, strconv.Itoa(groupSize)),
	}, true
}
