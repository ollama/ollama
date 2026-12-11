package inkling2

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Short target forwards cover the anchor and up to seven draft proposals.
const shortTargetRows = 8

// projectTarget gives each row the same result in short prefill, ordinary
// decode, and draft verification. Different MLX kernels round BF16 results
// differently, and the routed experts can amplify that difference. Short
// products compute each row independently; without them, tiles are padded to
// one matrix shape. Flatten requests before partitioning the rows so joining a
// batch cannot change the kernel either. Larger prefill forwards keep the
// usual projection path.
func projectTarget(projection *nn.Linear, x *mlx.Array) *mlx.Array {
	return projectTargetWithFallback(projection, x, projection.Forward)
}

func projectTargetWithFallback(projection *nn.Linear, x *mlx.Array, fallback func(*mlx.Array) *mlx.Array) *mlx.Array {
	if x.NumDims() != 3 || x.Dim(1) > shortTargetRows || x.Dim(0)*x.Dim(1) == 0 {
		return fallback(x)
	}
	return projectTiles(x, func(tile *mlx.Array, n int) *mlx.Array {
		if projection.Bias == nil {
			if result := shortMatmul(tile, projection.Weight); result != nil {
				return result
			}
		}
		if n < shortTargetRows {
			tile = mlx.PadConstant(tile, []int{0}, []int{0}, []int{shortTargetRows - n})
		}
		result := fallback(tile)
		if n < shortTargetRows {
			result = result.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		return result
	})
}

// projectTiles computes x [rows, tokens, hidden] as independent
// shortTargetRows tiles of product, so a row's result does not depend on the
// rows computed with it; product takes one tile [n, hidden] and returns its
// [n, columns] product, padding the tile itself where it needs a full one.
func projectTiles(x *mlx.Array, product func(tile *mlx.Array, n int) *mlx.Array) *mlx.Array {
	rows, tokens, hidden := x.Dim(0), x.Dim(1), x.Dim(2)
	total := rows * tokens
	x = x.Reshape(total, hidden)
	var results []*mlx.Array
	for begin := 0; begin < total; begin += shortTargetRows {
		end := min(total, begin+shortTargetRows)
		n := end - begin
		tile := x
		if n < total {
			tile = x.Slice(mlx.Slice(begin, end), mlx.Slice())
		}
		results = append(results, product(tile, n))
	}
	out := results[0]
	if len(results) > 1 {
		out = mlx.Concatenate(results, 0)
	}
	return out.Reshape(rows, tokens, out.Dim(1))
}
