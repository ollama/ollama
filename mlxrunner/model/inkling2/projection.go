package inkling2

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Short target forwards cover the anchor and up to fifteen draft proposals:
// a block of eight or a verification tree of up to sixteen rows.
const shortTargetRows = 16

// shortTileRows is the rows of one short product tile. Rows past it take
// further tiles, each computed independently, so a row's result does not
// depend on the rows computed with it. Metal's short products keep each row's
// sums in their own order whatever the tile holds, so one tile reads the
// weight once for a whole verification tree; the padded fallback products
// keep eight-row tiles, so decode pads less.
var shortTileRows = func() int {
	if mlx.MetalIsAvailable() {
		return shortMatmulRows
	}
	return 8
}()

// projectTarget gives each row the same result in short prefill, ordinary
// decode, and draft verification. Different MLX kernels round BF16 results
// differently, and the routed experts can amplify that difference. Short
// products compute each row independently; without them, tiles are padded to
// one matrix shape. Flatten requests before partitioning the rows so joining a
// batch cannot change the kernel either. Larger prefill forwards keep the
// usual projection path.
// forwardLive holds the live lengths of the rows of the forward being built
// when some row ends in padding, and nil otherwise. Products whose kernels
// depend on their row count take only a row's live tokens.
var forwardLive []int32

// liveRows is the live length of row i of a forward of the given width.
func liveRows(i, width int) int {
	if forwardLive == nil || i >= len(forwardLive) {
		return width
	}
	return min(int(forwardLive[i]), width)
}

func projectTarget(projection *nn.Linear, x *mlx.Array) *mlx.Array {
	if x.NumDims() == 3 && x.Dim(0) > 1 && x.Dim(1) > shortTargetRows {
		// MLX picks the product's kernel by its row count. Each sequence of a
		// joint prefill takes the product it takes alone.
		rows := make([]*mlx.Array, x.Dim(0))
		for i := range rows {
			live := liveRows(i, x.Dim(1))
			rows[i] = projection.Forward(x.Slice(mlx.Slice(i, i+1), mlx.Slice(0, live), mlx.Slice()))
			if live < x.Dim(1) {
				rows[i] = mlx.PadConstant(rows[i], []int{1}, []int{0}, []int{x.Dim(1) - live})
			}
		}
		return mlx.Concatenate(rows, 0)
	}
	if x.NumDims() != 3 || x.Dim(1) > shortTargetRows || x.Dim(0)*x.Dim(1) == 0 {
		return projection.Forward(x)
	}
	return projectTiles(x, func(tile *mlx.Array, n int) *mlx.Array {
		if projection.Bias == nil {
			if result := shortMatmul(tile, projection.Weight); result != nil {
				return result
			}
		}
		if n < shortTileRows {
			tile = mlx.PadConstant(tile, []int{0}, []int{0}, []int{shortTileRows - n})
		}
		result := projection.Forward(tile)
		if n < shortTileRows {
			result = result.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		return result
	})
}

// projectTiles computes x [rows, tokens, hidden] as independent
// shortTileRows tiles of product, so a row's result does not depend on the
// rows computed with it; product takes one tile [n, hidden] and returns its
// [n, columns] product, padding the tile itself where it needs a full one.
func projectTiles(x *mlx.Array, product func(tile *mlx.Array, n int) *mlx.Array) *mlx.Array {
	rows, tokens, hidden := x.Dim(0), x.Dim(1), x.Dim(2)
	total := rows * tokens
	x = x.Reshape(total, hidden)
	var results []*mlx.Array
	for begin := 0; begin < total; begin += shortTileRows {
		end := min(total, begin+shortTileRows)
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
