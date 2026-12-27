package gemma4

import (
	"fmt"

	"github.com/ollama/ollama/mlxrunner/model"
)

var _ model.SkippedTensorsModel = (*Model)(nil)

// SkippedTensorNames excludes the frozen shared-KV sidecar before MLX
// materializes it. Match every supported text namespace because weightPrefix
// is not resolved until LoadWeights. Donor layers retain all their tensors.
func (m *Model) SkippedTensorNames() []string {
	if m.TextConfig == nil || len(m.KVShareMap) == 0 {
		return nil
	}
	var names []string
	for i := range m.NumHiddenLayers {
		if _, shared := m.KVShareMap[i]; !shared {
			continue
		}
		for _, prefix := range weightPrefixes {
			for _, projection := range []string{"k_proj", "v_proj", "k_norm"} {
				weight := fmt.Sprintf("%slayers.%d.self_attn.%s.weight", prefix, i, projection)
				// Include original safetensors companions and older imports.
				for _, suffix := range []string{"", ".scale", ".bias", "_scale", "_qbias", ".global_scale", "_scale_2", ".input_scale", ".input_global_scale"} {
					names = append(names, weight+suffix)
				}
			}
		}
	}
	return names
}
