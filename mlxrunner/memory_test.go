package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/mlxrunner/model"
)

func TestHostBackedTensorSelectorsRegistered(t *testing.T) {
	for _, arch := range []string{
		"DeepseekV41ForCausalLM",
		"Qwen4ExpForConditionalGeneration",
		"Qwen4MoeForConditionalGeneration",
	} {
		if selector, ok := model.HostBackedTensorSelector(arch); !ok || selector == nil {
			t.Errorf("no host-backed tensor selector for %s", arch)
		}
	}
	if _, ok := model.HostBackedTensorSelector("LlamaForCausalLM"); ok {
		t.Error("ordinary model unexpectedly has a host-backed tensor selector")
	}
}
