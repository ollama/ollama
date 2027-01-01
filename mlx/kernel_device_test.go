package mlx

import (
	"testing"
)

func TestAppleGPU(t *testing.T) {
	type device struct {
		generation int
		size       byte
	}
	for architecture, want := range map[string]device{
		"applegpu_g17s": {17, 's'},
		"applegpu_g15d": {15, 'd'},
		"applegpu_g14d": {14, 'd'},
		"applegpu_g13g": {13, 'g'},
		"applegpu_g":    {},
		"applegpu_gxs":  {},
		"sm_90":         {},
		"":              {},
	} {
		generation, size := appleGPU(architecture)
		if got := (device{generation, size}); got != want {
			t.Errorf("appleGPU(%q) = %v, want %v", architecture, got, want)
		}
	}
}

// The device ladders keep the stock path where M2 can reject a pipeline when
// it is evaluated, and otherwise follow the measured tunings.
func TestKernelDeviceTuning(t *testing.T) {
	t.Run("nvfp4_quantize", func(t *testing.T) {
		// Values per thread for 8, 64 and 129 rows of 2304, then 8 rows of 1152.
		for arch, want := range map[string][4]int{
			"applegpu_g14d": {16, 16, 16, 16},
			"applegpu_g14s": {16, 16, 16, 16},
			"applegpu_g15d": {4, 4, 16, 2},
			"applegpu_g16s": {4, 16, 16, 2},
			"applegpu_g17s": {4, 4, 16, 2},
			"applegpu_g17d": {4, 4, 16, 2},
		} {
			got := [4]int{
				TuneNVFP4Quantize(8, 2304, arch), TuneNVFP4Quantize(64, 2304, arch),
				TuneNVFP4Quantize(129, 2304, arch), TuneNVFP4Quantize(8, 1152, arch),
			}
			if got != want {
				t.Errorf("%s: %v, want %v", arch, got, want)
			}
		}
	})
}
