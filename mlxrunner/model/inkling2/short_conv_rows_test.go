package inkling2

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestShortConvolutionRowBindings(t *testing.T) {
	for rows := 2; rows <= shortTargetRows; rows++ {
		kernel := shortConvolutionRowKernels()[rows]
		if kernel == nil {
			t.Fatalf("missing generated row variant %d", rows)
		}
		spec := kernel.Spec()
		if len(spec.Inputs) != rows+4 || len(spec.Outputs) != rows+1 || !spec.Strided || spec.Metal.Source != "" {
			t.Fatalf("invalid specification for %d rows", rows)
		}
		for row := range rows {
			state, next := spec.Inputs[4+row], spec.Outputs[1+row]
			binding := fmt.Sprintf("case %d: state = %s; next = %s; stateTapStride = %s_strides[1]; stateChannelStride = %s_strides[2];", row, state, next, state, state)
			if !strings.Contains(spec.CUDA.Source, binding) {
				t.Fatalf("missing separate history binding for row %d of %d", row, rows)
			}
		}
	}
}

func TestCUDAShortConvolutionIndependentRows(t *testing.T) {
	for _, test := range []struct {
		name                 string
		rows, taps, channels int
		dynamic, residual    bool
	}{
		{name: "fixed_B2", rows: 2, taps: 2, channels: 1024},
		{name: "dynamic_B5", rows: 5, taps: 4, channels: 1024, dynamic: true},
		{name: "residual_B8", rows: 8, taps: 4, channels: 2304, residual: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			withMLXThread(t, func(mt *mlxtest.T) {
				if !mlx.CUDAIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
					mt.Skip("requires RTX Spark CUDA")
				}
				rng := rand.New(rand.NewPCG(481, 631))
				const dtype = mlx.DTypeBFloat16
				x := draftTestValues(rng, 0.4, test.rows, 1, test.channels+16).
					Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, test.channels))
				w := draftTestValues(rng, 0.19, test.taps, test.channels+8).Slice(mlx.Slice(), mlx.Slice(0, test.channels)).AsType(mlx.DTypeFloat32)
				var dynamic, residual *mlx.Array
				heads, terms, out := 1, test.taps+1, dtype
				if test.dynamic {
					heads, terms = 8, 2*test.taps+1
					dynamic = draftTestValues(rng, 0.22, test.rows, 1, heads*test.taps+8).
						Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, heads*test.taps))
				}
				if test.residual {
					out = mlx.DTypeFloat32
					residual = draftTestValues(rng, 0.2, test.rows, 1, test.channels+24).AsType(out).
						Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, test.channels))
				}
				scale := float32(1 / math.Sqrt(float64(terms)))
				b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, test.rows, 1), SeqOffsets: make([]int32, test.rows), SeqQueryLens: make([]int32, test.rows)}
				control, candidate := make([][]cache.Cache, test.rows), make([][]cache.Cache, test.rows)
				for i := range test.rows {
					at := 3 + 3*i
					b.SeqOffsets[i], b.SeqQueryLens[i] = int32(at), 1
					conv := draftTestValues(rng, 0.3, 1, test.taps-1, test.channels+8).
						Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, test.channels))
					delta := mlx.FromValues([]float32{float32(i + 1)}, 1, 1, 1, 1)
					seed := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, at), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(at)}}
					for _, owners := range [][][]cache.Cache{control, candidate} {
						owner := cache.NewRecurrentCache(int32(test.taps-1), int32(test.channels), 1, 1, 1)
						defer owner.Free()
						owner.Put(seed, []*mlx.Array{conv}, []*mlx.Array{delta})
						owner.PrepareSnapshots([]int{at + 1})
						owners[i] = []cache.Cache{owner}
					}
				}
				flat, err := cache.Batch(control)
				if err != nil {
					mt.Fatal(err)
				}
				rows, err := cache.Batch(candidate)
				if err != nil {
					mt.Fatal(err)
				}
				old := flat[0].(cache.Recurrent)
				history := old.Get(b, dtype)
				want, next := shortConvolutionLaunch(history.ConvState(), x, w, dynamic, residual, heads, scale, out)
				if want == nil || next == nil {
					mt.Fatal("ordinary fused convolution declined")
				}
				putConvStates(old, b, history, x, next)
				bad := cache.TryConvolutionRows(rows[0], b, dtype, out, func(histories []*mlx.Array) (*mlx.Array, []*mlx.Array) {
					results := make([]*mlx.Array, len(histories))
					for i, h := range histories[:len(histories)-1] {
						results[i] = mlx.Zeros(dtype, h.Dims()...)
					}
					return mlx.Zeros(out, test.rows, 1, test.channels), results
				})
				if bad != nil {
					mt.Fatal("partial response must decline")
				}
				for i, owner := range candidate {
					if owner[0].Offset() != int(b.SeqOffsets[i]) {
						mt.Fatalf("invalid response partially advanced row %d", i)
					}
				}
				got := shortConvolutionRows(rows[0], b, x, w, dynamic, residual, heads, scale, out)
				if got == nil {
					mt.Fatal("independent CUDA convolution declined")
				}
				requireIdentical(mt, "convolution output", got, want)
				for i := range candidate {
					at := int(b.SeqOffsets[i]) + 1
					left, right := control[i][0], candidate[i][0]
					if left.Offset() != at || right.Offset() != at {
						mt.Fatalf("wrong end offset for row %d", i)
					}
					checkShortConvolutionRowState(mt, left, right, at)
				}
			})
		})
	}
}

func checkShortConvolutionRowState(t *mlxtest.T, control, candidate cache.Cache, at int) {
	t.Helper()
	leftSnaps, rightSnaps := control.TakeSnapshots(), candidate.TakeSnapshots()
	if len(leftSnaps) != 1 || len(rightSnaps) != 1 || leftSnaps[0] == nil || rightSnaps[0] == nil {
		t.Fatal("scheduled-end snapshot missing")
	}
	defer leftSnaps[0].Close()
	defer rightSnaps[0].Close()
	left, right := control.(cache.SnapshotCodec), candidate.(cache.SnapshotCodec)
	for _, capture := range [][2]cache.Snapshot{{nil, nil}, {leftSnaps[0], rightSnaps[0]}} {
		a, b := left.SnapshotData(capture[0]), right.SnapshotData(capture[1])
		if a.End != at || b.End != at || len(a.Arrays) != 2 || len(b.Arrays) != 2 {
			t.Fatal("malformed owner state or snapshot")
		}
		requireIdentical(t, "convolution history", b.Arrays[0], a.Arrays[0])
		requireIdentical(t, "unchanged per-owner delta", b.Arrays[1], a.Arrays[1])
	}
}
