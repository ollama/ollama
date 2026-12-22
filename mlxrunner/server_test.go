package mlxrunner

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestRunnerWithoutCUDADevice(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires a CUDA build of MLX")
		}
	})

	if os.Getenv("CUDA_VISIBLE_DEVICES") == "-1" {
		err := run(t.Context(), "", 0, 0)
		if err == nil || !strings.Contains(err.Error(), "no CUDA device") {
			t.Fatalf("expected a missing CUDA device error before model load, got %v", err)
		}
		return
	}

	// CUDA reads device visibility on first use, so start a fresh process.
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$")
	cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES=-1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("runner without a CUDA device: %v\n%s", err, out)
	}
}
