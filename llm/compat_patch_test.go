package llm

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestCUDANormKernelPatchesSetLaunchBounds(t *testing.T) {
	patches, err := filepath.Glob(filepath.Join("..", "llama", "compat", "*.patch"))
	if err != nil {
		t.Fatal(err)
	}

	var added []string
	for _, path := range patches {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		text := string(data)
		if !strings.Contains(text, "diff --git a/ggml/src/ggml-cuda/norm.cu b/ggml/src/ggml-cuda/norm.cu") {
			continue
		}
		for _, line := range strings.Split(text, "\n") {
			if strings.HasPrefix(line, "+") && !strings.HasPrefix(line, "+++") {
				added = append(added, strings.TrimPrefix(line, "+"))
			}
		}
	}

	kernels := []string{
		"norm_f32",
		"group_norm_f32",
		"rms_norm_f32",
		"rms_norm_back_f32",
		"l2_norm_f32",
		"l2_clip_f32",
	}
	for _, kernel := range kernels {
		t.Run(kernel, func(t *testing.T) {
			decl := regexp.MustCompile(`__global__\s+void\s+__launch_bounds__\(block_size,\s*1\)\s+` + kernel + `\b`)
			for _, line := range added {
				if decl.MatchString(line) {
					return
				}
			}
			t.Fatalf("norm kernel %s lacks __launch_bounds__(block_size, 1); 1024-thread launches can exceed sm_61's 64-register-per-thread limit and fail with \"too many resources requested for launch\"", kernel)
		})
	}
}
