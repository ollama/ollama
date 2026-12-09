package inkling2

import (
	"fmt"
	"os"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestZZRelSupported(t *testing.T) {
	if os.Getenv("ZZ_SUP") == "" {
		t.Skip()
	}
	withMLXThread(t, func(t *mlxtest.T) {
		for _, queries := range []int{1, 2, 3, 4, 8} {
			q, k, v, table, sink := relativeAttentionTestInputs(queries, 8192, 24, 8, 128, 1024)
			parts := relativeAttentionSplitPass(relativeAttentionMMAPart, q, k, v, table, sink, 0, 0.08, 64)
			st := parts[1].Reshape(-1).Slice(mlx.Slice(0, 1)).Floats()
			fmt.Printf("queries=%d stat0=%v\n", queries, st)
		}
	})
}
