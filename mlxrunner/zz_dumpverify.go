package mlxrunner

// Local probe (not for upstream).

import (
	"os"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
)

var dumpVerifyCount int

func probeDumpVerify(rounds int, hidden *mlx.Array, layers []cache.Layer) {
	path := os.Getenv("INK_VERIFYDUMP")
	if path == "" || rounds != 4 {
		return
	}
	dumpVerifyCount++
	if dumpVerifyCount != 20 {
		return
	}
	mlx.PrintGraphTo(path, hidden)
	dumpStateNext = true
}

var dumpStateNext bool

func probeDumpState(rounds int, state []*mlx.Array) {
	if !dumpStateNext || rounds != 4 {
		return
	}
	dumpStateNext = false
	mlx.PrintGraphTo(os.Getenv("INK_VERIFYDUMP")+".state", state...)
}
