package inkling2

// A package may carry the attention projections as 8-bit affine weights
// (group 64) in place of the BF16 weights; the loader reads them as is and
// otherwise runs the BF16 weights. Prompts longer than the short rows read
// the 8-bit weights through MLX's quantized matmul; short tiles run the
// 8-bit short matmuls, padded to eight rows so a row's result does not
// depend on the width computed with it.

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// q8Group is the affine quantization group of the 8-bit weights: a multiple
// of the 8 values a lane loads, so one scale and bias cover a load8q read,
// and 64 matches MLX's quantized-matmul convention the wide path shares.
const q8Group = 64

// shapeOnly stands in for the BF16 weight of an 8-bit projection: a
// zero-stride [rows, cols] view for the code that reads its dimensions,
// holding no weight memory. Nothing multiplies by it.
func shapeOnly(rows, cols int) *mlx.Array {
	return mlx.BroadcastTo(mlx.Zeros(mlx.DTypeBFloat16, 1, 1), int32(rows), int32(cols))
}

// q8Linear is a projection's 8-bit affine weight: weight [rows, K/4]
// (uint32, four values per word, low byte first) with BF16 scales and biases
// [rows, K/64].
type q8Linear struct {
	Weight, Scales, Biases *mlx.Array
}

// stackQ8 stacks 8-bit weights along their output rows. Groups run along K,
// so the stack equals the 8-bit weight of the stacked rows.
func stackQ8(parts []*q8Linear) *q8Linear {
	var weights, scales, biases []*mlx.Array
	for _, p := range parts {
		weights, scales, biases = append(weights, p.Weight), append(scales, p.Scales), append(biases, p.Biases)
	}
	return &q8Linear{Weight: mlx.Concatenate(weights, 0), Scales: mlx.Concatenate(scales, 0), Biases: mlx.Concatenate(biases, 0)}
}

// slice returns the weight of output rows [start, end); groups run along K,
// so row slices of the quantized arrays are exact.
func (q *q8Linear) slice(start, end int) *q8Linear {
	at := mlx.Slice(start, end)
	return &q8Linear{
		Weight: q.Weight.Slice(at, mlx.Slice()),
		Scales: q.Scales.Slice(at, mlx.Slice()),
		Biases: q.Biases.Slice(at, mlx.Slice()),
	}
}

// product is the wide-row path: MLX's quantized matmul over the weight.
func (q *q8Linear) product(x *mlx.Array) *mlx.Array {
	return mlx.QuantizedMatmul(x, q.Weight, q.Scales, q.Biases, true, q8Group, 8, "affine", nil)
}

// groupedProjection is groupedShortMatmul on the stacked projection, reading
// the 8-bit copy when there is one.
func (a selfAttention) groupedProjection(x *mlx.Array, seqs, rows, rowStride, groupStride int, ends [2]int, squares *mlx.Array, epsilon float32) *mlx.Array {
	if q8 := a.ProjectionQ8; q8 != nil {
		return groupedShortMatmulFor(x, rows, rowStride, groupStride, ends, q8.Weight, q8.Scales, q8.Biases, squares, epsilon, batchedTensorQ8(seqs, rows))
	}
	return groupedShortMatmul(x, rows, rowStride, groupStride, ends, a.Projection.Weight, nil, nil, squares, epsilon)
}

// projectTargetQ8 is projectTarget on the 8-bit copy when there is one.
func projectTargetQ8(projection *nn.Linear, q8 *q8Linear, x *mlx.Array) *mlx.Array {
	if q8 == nil {
		return projectTarget(projection, x)
	}
	if x.NumDims() != 3 || x.Dim(1) > shortTargetRows || x.Dim(0)*x.Dim(1) == 0 {
		return q8.product(x)
	}
	batched := batchedTensorQ8(x.Dim(0), x.Dim(0)*x.Dim(1))
	return projectTiles(x, func(tile *mlx.Array, n int) *mlx.Array {
		if batched {
			if out := tensorShortMatmulQ8(tile, q8.Weight, q8.Scales, q8.Biases); out != nil {
				return out
			}
		}
		if out := shortMatmulQ8(tile, q8.Weight, q8.Scales, q8.Biases); out != nil {
			return out
		}
		if n < shortTileRows {
			tile = mlx.PadConstant(tile, []int{0}, []int{0}, []int{shortTileRows - n})
		}
		out := mlx.QuantizedMatmul(tile, q8.Weight, q8.Scales, q8.Biases, true, q8Group, 8, "affine", nil)
		if n < shortTileRows {
			out = out.Slice(mlx.Slice(0, n), mlx.Slice())
		}
		return out
	})
}
