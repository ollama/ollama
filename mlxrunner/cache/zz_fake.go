package cache

// Local probe (not for upstream): timing upper bounds only.

import (
	"fmt"
	"os"

	"github.com/ollama/ollama/mlx"
)

var zzFakeStack = os.Getenv("INK_FAKESTACK") != ""

var (
	zzFakes     = map[string]*mlx.Array{}
	zzFakeScope = mlx.NewScope()
)

func zzFake(row *mlx.Array, rows int) *mlx.Array {
	dims := append([]int{rows}, row.Dims()[1:]...)
	key := fmt.Sprint(dims, row.DType())
	a := zzFakes[key]
	if a == nil {
		a = mlx.Zeros(row.DType(), dims...)
		zzFakeScope.Attach(a)
		mlx.Eval(a)
		zzFakes[key] = a
	}
	return a.Clone()
}
