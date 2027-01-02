package create

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// decodeSourceFP8TensorPadded is the earlier block-FP8 decode: pad the weight
// out to whole 128x128 blocks, scale each block, then slice the padding off.
func decodeSourceFP8TensorPadded(weight, scale *mlx.Array) *mlx.Array {
	shape := weight.Dims()
	rank := len(shape)
	lead := make([]int32, rank-2)
	for i, d := range shape[:rank-2] {
		lead[i] = int32(d)
	}
	rows, cols := shape[rank-2], shape[rank-1]
	sr, sc := (rows+127)/128, (cols+127)/128

	decoded := mlx.FromFP8(weight, mlx.DTypeBFloat16)
	decoded = mlx.PadConstant(decoded, []int{rank - 2, rank - 1}, []int{0, 0}, []int{128*sr - rows, 128*sc - cols})
	decoded = mlx.Reshape(decoded, append(slices.Clone(lead), int32(sr), 128, int32(sc), 128)...)
	scale = mlx.ExpandDims(mlx.ExpandDims(scale, rank-1), rank+1)
	decoded = mlx.Mul(decoded, scale).AsType(mlx.DTypeBFloat16)
	decoded = mlx.Reshape(decoded, append(slices.Clone(lead), int32(128*sr), int32(128*sc))...)
	return mlx.SliceStartStop(decoded, make([]int32, rank), append(slices.Clone(lead), int32(rows), int32(cols)))
}

// Decoding must match the padded decode exactly, including weights whose edge
// blocks only partly cover them and degenerate stacked weights.
func TestDecodeSourceFP8Tensor(t *testing.T) {
	mlxtest.SkipIfUnavailable(t)
	rng := rand.New(rand.NewPCG(1, 2))
	for _, shape := range [][]int{{256, 384}, {200, 300}, {128, 200}, {2, 130, 256}, {64, 1, 1}} {
		for _, scaleType := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16} {
			rank := len(shape)
			scaleShape := slices.Clone(shape)
			scaleShape[rank-2] = (shape[rank-2] + 127) / 128
			scaleShape[rank-1] = (shape[rank-1] + 127) / 128

			codes := make([]uint8, prod(shape))
			for i := range codes {
				codes[i] = uint8(rng.IntN(256))
				if codes[i]&0x7f == 0x7f { // E4M3 NaN
					codes[i]--
				}
			}
			scales := make([]float32, prod(scaleShape))
			for i := range scales {
				scales[i] = rng.Float32()
			}

			err := runOnMLXThread(context.Background(), func() (err error) {
				mlx.Scoped(func() {
					weight := mlx.FromValues(codes, shape...)
					scale := mlx.FromValues(scales, scaleShape...).AsType(scaleType)
					var got *mlx.Array
					if got, err = decodeSourceFP8Tensor(weight, scale); err != nil {
						return
					}
					if !slices.Equal(got.Dims(), shape) || got.DType() != mlx.DTypeBFloat16 {
						err = fmt.Errorf("decoded %v %v, want %v BF16", got.Dims(), got.DType(), shape)
						return
					}
					want := decodeSourceFP8TensorPadded(weight, scale)
					if !slices.Equal(got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()) {
						err = errors.New("decoded values differ from the padded decode")
					}
				})
				return err
			})
			if err != nil {
				t.Errorf("%v with %v scale: %v", shape, scaleType, err)
			}
		}
	}
}

// A degenerate stacked weight decodes at its own size: padding each [1, 1]
// slice out to a whole 128x128 block would allocate 16384 times as much.
func TestDecodeSourceFP8TensorDegenerateMemory(t *testing.T) {
	mlxtest.SkipIfUnavailable(t)
	const n = 4096
	err := runOnMLXThread(context.Background(), func() (err error) {
		mlx.Scoped(func() {
			weight := mlx.FromValues(make([]uint8, n), n, 1, 1)
			scale := mlx.FromValues(make([]float32, n), n, 1, 1)
			mlx.Eval(weight, scale)
			var got *mlx.Array
			if got, err = decodeSourceFP8Tensor(weight, scale); err != nil {
				return
			}
			baseline := mlx.ActiveMemory()
			peak := mlx.MeasurePeakMemory(func() { mlx.Eval(got) })
			if used := peak - baseline; used > 1<<20 {
				err = fmt.Errorf("decoding a [%d, 1, 1] weight allocated %d bytes", n, used)
			}
		})
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
}

func prod(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}
