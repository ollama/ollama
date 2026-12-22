package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestShouldUseUncachedWeightReads(t *testing.T) {
	const gib = 1 << 30
	tests := []struct {
		name    string
		weights int64
		limit   int64
		memory  discover.MemoryHeadroom
		want    bool
	}{
		{
			name: "regular load at half the working set", weights: 12 * gib, limit: 24 * gib,
			memory: discover.MemoryHeadroom{RAMLimit: 32 * gib, AvailableRAM: 30 * gib},
		},
		{
			name: "large model on a 512 GiB Mac", weights: 424 * gib, limit: 480 * gib,
			memory: discover.MemoryHeadroom{RAMLimit: 512 * gib, AvailableRAM: 504 * gib}, want: true,
		},
		{
			name: "same weights fit twice on the larger Mac", weights: 187 * gib, limit: 480 * gib,
			memory: discover.MemoryHeadroom{RAMLimit: 512 * gib, AvailableRAM: 504 * gib},
		},
		{
			name: "same weights need uncached reads on a smaller Mac", weights: 187 * gib, limit: 224 * gib,
			memory: discover.MemoryHeadroom{RAMLimit: 256 * gib, AvailableRAM: 250 * gib}, want: true,
		},
		{
			name: "other processes reduce available RAM", weights: 12 * gib, limit: 48 * gib,
			memory: discover.MemoryHeadroom{RAMLimit: 64 * gib, AvailableRAM: 18 * gib}, want: true,
		},
		{
			name: "pressure limits use of reclaimable pages", weights: 12 * gib, limit: 48 * gib,
			memory: discover.MemoryHeadroom{
				RAMLimit: 64 * gib, AvailableRAM: 40 * gib, FreeMemoryAboveTarget: new(int64(16 * gib)), Pressure: discover.PressureElevated,
			},
			want: true,
		},
		{
			name: "healthy system can use reclaimable pages", weights: 12 * gib, limit: 48 * gib,
			memory: discover.MemoryHeadroom{
				RAMLimit: 64 * gib, AvailableRAM: 40 * gib, FreeMemoryAboveTarget: new(int64(16 * gib)), Pressure: discover.PressureNormal,
			},
		},
		{name: "missing host sample still uses Metal limit", weights: 20 * gib, limit: 24 * gib, want: true},
		{name: "missing estimates", weights: 12 * gib},
		{name: "empty tensor list", limit: 24 * gib},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := shouldUseUncachedWeightReads(test.weights, test.limit, test.memory); got != test.want {
				t.Errorf("shouldUseUncachedWeightReads = %v, want %v", got, test.want)
			}
		})
	}
}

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
