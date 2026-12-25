package server

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestSchedParallelCapacity(t *testing.T) {
	for _, family := range []string{"llama", "mllama", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe", "qwen3next", "lfm2", "lfm2moe", "nemotron_h", "nemotron_h_moe", "nemotron_h_omni"} {
		for _, format := range []string{"gguf", "safetensors"} {
			for _, parallel := range []int{1, 2} {
				for _, capability := range []string{"completion", "embedding", "decision", "speech"} {
					t.Run(fmt.Sprintf("%s/%s/%d/%s", family, format, parallel, capability), func(t *testing.T) {
						t.Setenv("OLLAMA_NUM_PARALLEL", fmt.Sprint(parallel))
						m := &Model{ShortName: "test", Config: model.ConfigV2{ModelFormat: format, ModelFamily: family, Capabilities: []string{capability}}}
						want := parallel
						if format == "gguf" && capability != "completion" {
							want = 1
						}
						if got := runnerParallelism(m, m.CheckCapabilities(model.CapabilityCompletion) == nil); got != want {
							t.Fatalf("parallel = %d, want %d", got, want)
						}
					})
				}
			}
		}
	}
}
