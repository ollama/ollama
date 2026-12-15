package inkling2

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestCUDASharedMXFP8Widths(t *testing.T) {
	// Original routes from physical tail visits 44–47. Prefixes preserve
	// route order and exercise both reused and distinct experts.
	routes := [4][64]uint32{
		{
			51, 127, 93, 23, 80, 26, 112, 7,
			7, 23, 93, 54, 127, 126, 42, 80,
			124, 46, 45, 70, 57, 127, 7, 126,
			23, 46, 57, 7, 71, 70, 127, 14,
			0, 46, 16, 80, 54, 93, 98, 91,
			51, 127, 93, 23, 26, 44, 87, 112,
			116, 44, 26, 86, 0, 80, 127, 93,
			54, 93, 3, 23, 46, 0, 127, 39,
		}, {
			82, 123, 111, 76, 49, 15, 16, 107,
			105, 114, 116, 2, 31, 13, 90, 22,
			123, 17, 74, 83, 107, 46, 82, 77,
			26, 114, 112, 2, 104, 17, 98, 77,
			17, 34, 49, 80, 57, 126, 76, 36,
			82, 123, 15, 59, 126, 111, 76, 42,
			26, 42, 57, 76, 126, 101, 59, 105,
			24, 26, 17, 105, 49, 116, 112, 127,
		}, {
			31, 37, 83, 42, 118, 90, 59, 121,
			118, 83, 115, 8, 121, 100, 76, 31,
			54, 26, 21, 31, 87, 121, 59, 24,
			115, 45, 118, 66, 121, 100, 31, 74,
			31, 96, 37, 83, 121, 8, 22, 39,
			31, 42, 83, 37, 59, 118, 90, 121,
			75, 31, 37, 83, 40, 109, 90, 118,
			118, 31, 8, 83, 99, 115, 76, 100,
		}, {
			109, 95, 71, 83, 102, 25, 12, 108,
			10, 14, 57, 26, 20, 76, 67, 100,
			60, 64, 47, 90, 112, 44, 117, 120,
			51, 10, 26, 113, 76, 18, 20, 14,
			16, 61, 101, 89, 6, 37, 48, 83,
			109, 95, 71, 25, 102, 83, 99, 12,
			12, 83, 99, 109, 89, 95, 125, 87,
			10, 26, 14, 57, 76, 20, 113, 2,
		},
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !supportsSharedMXFP8Test() || mlx.MetalIsAvailable() {
			t.Skip("requires SM121 CUDA")
		}
		mlx.Scoped(func() {
			const topK, rowStride = mxfp8SharedTopK, 128
			e, x, _, scores := sharedMXFP8Fixture(8)
			mlx.Eval(e.GateUp.Weight, e.GateUp.BlockScales, e.Down.Weight, e.Down.BlockScales, x, scores)
			for rows := 2; rows <= mxfp8SharedRows; rows++ {
				patterns := routes[:1]
				if rows == 2 || rows == 4 || rows == 8 {
					patterns = routes[:]
				}
				for visit, pattern := range patterns {
					mlx.Scoped(func() {
						padded := make([]uint32, rows*rowStride)
						for row := range rows {
							copy(padded[row*rowStride:], pattern[row*topK:(row+1)*topK])
						}
						ids := mlx.FromValues(padded, rows, rowStride).Slice(mlx.Slice(), mlx.Slice(0, topK))
						activations := x.Slice(mlx.Slice(0, rows), mlx.Slice())
						weights := scores.Slice(mlx.Slice(0, rows), mlx.Slice())
						table := sharedMXFP8RouteTable(ids, rows)
						if table == nil || !slices.Equal(table.Dims(), []int{rows * topK, 2 + mxfp8SharedGroupSize}) {
							t.Fatalf("B%d visit %d route table declined or has the wrong shape", rows, 44+visit)
						}
						checkSharedMXFP8RouteOrder(t, table, pattern[:rows*topK])
						compare := func(label string, bank expertBank, input *mlx.Array, stride int) *mlx.Array {
							values := mxfp8ExpertInput(input)
							want := mlx.GatherQMM(values, bank.Weight, bank.BlockScales, nil, nil, ids, true, 32, 8, "mxfp8", nil, false)
							got := sharedMXFP8Product(bank, values, table, rows, stride)
							if got == nil || got.DType() != mlx.DTypeFloat32 || !slices.Equal(got.Dims(), want.Dims()) {
								t.Fatalf("B%d visit %d %s must return the stock FP32 shape", rows, 44+visit, label)
							}
							if err := requireExact(label, got, want); err != nil {
								t.Fatalf("B%d visit %d: %v", rows, 44+visit, err)
							}
							return want
						}
						gateUp := compare("gate/up", e.GateUp, activations.ExpandDims(1).ExpandDims(1), topK)
						gate, up := splitGateUp(gateUp.AsType(mlx.DTypeBFloat16).AsType(mlx.DTypeFloat32))
						intermediate := weightedSwiGLU(gate, up, weights, e.gateCap, e.upCap, mlx.DTypeBFloat16)
						compare("down", e.Down, intermediate, 1)
						got := e.combine(activations, ids, weights, rows, false)
						if got == nil || got.DType() != mlx.DTypeBFloat16 {
							t.Fatalf("B%d visit %d must return BF16", rows, 44+visit)
						}
						if err := requireExact("complete BF16 expert result", got, stockMXFP8Decode(e, activations, ids, weights)); err != nil {
							t.Fatalf("B%d visit %d: %v", rows, 44+visit, err)
						}
						if rows == 2 {
							first := func(a *mlx.Array) *mlx.Array {
								return a.Slice(mlx.Slice(0, 1), mlx.Slice())
							}
							if e.combineSharedMXFP8Q1(activations, ids, weights, 1) != nil ||
								e.combineSharedMXFP8Q1(first(activations), first(ids), first(weights), 1) != nil ||
								e.combineSharedMXFP8Q1(activations, ids.AsType(mlx.DTypeInt32), weights, rows) != nil {
								t.Fatal("Shared MXFP8 admitted B1, a multi-query activation, or signed route IDs")
							}
						}
						t.Logf("shared_mxfp8_width_exact rows=%d visit=%d", rows, 44+visit)
					})
				}
			}
		})
	})
}

func checkSharedMXFP8RouteOrder(t *mlxtest.T, table *mlx.Array, routes []uint32) {
	t.Helper()
	const group, record = mxfp8SharedGroupSize, 2 + mxfp8SharedGroupSize
	got := table.Ints()
	for i, expert := range routes {
		previous := 0
		for _, id := range routes[:i] {
			if id == expert {
				previous++
			}
		}
		var want []int32
		if previous%group == 0 {
			for j, id := range routes[i:] {
				if id == expert {
					want = append(want, int32(i+j))
					if len(want) == group {
						break
					}
				}
			}
		}
		row := got[i*record : (i+1)*record]
		if row[0] != int32(len(want)) || (len(want) != 0 &&
			(row[1] != int32(expert) || !slices.Equal(row[2:2+len(want)], want))) {
			t.Fatalf("route %d table record %v does not preserve expert %d members %v", i, row, expert, want)
		}
	}
}

func TestCUDASharedMXFP8Products(t *testing.T) {
	for _, experts := range []int{8, 32, 64} {
		mlxtest.RunSubtest(t, fmt.Sprintf("experts%d", experts), func(t *mlxtest.T) {
			if !supportsSharedMXFP8Test() {
				t.Skip("requires SM121 CUDA")
			}
			mlx.Scoped(func() {
				e, x, ids, scores := sharedMXFP8Fixture(experts)
				table := sharedMXFP8RouteTable(ids, mxfp8SharedRows)
				if table == nil {
					t.Fatal("MXFP8 route table did not run")
				}
				compare := func(label string, bank expertBank, x *mlx.Array, stride int) *mlx.Array {
					values := mxfp8ExpertInput(x)
					want := mlx.GatherQMM(values, bank.Weight, bank.BlockScales, nil, nil, ids, true, 32, 8, "mxfp8", nil, false)
					got := sharedMXFP8Product(bank, values, table, mxfp8SharedRows, stride)
					if got == nil || got.DType() != mlx.DTypeFloat32 {
						t.Fatalf("%s must run and return FP32", label)
					}
					if err := requireExact(label, got, want); err != nil {
						t.Fatal(err)
					}
					return want
				}
				gateUp := compare("gate/up", e.GateUp, x.ExpandDims(1).ExpandDims(1), mxfp8SharedTopK)
				gate, up := splitGateUp(gateUp.AsType(x.DType()).AsType(mlx.DTypeFloat32))
				weighted := weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, x.DType())
				compare("down", e.Down, weighted, 1)
			})
		})
	}
}

func TestCUDASharedMXFP8Decode(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !supportsSharedMXFP8Test() {
			t.Skip("requires SM121 CUDA")
		}
		mlx.Scoped(func() {
			e, x, ids, scores := sharedMXFP8Fixture(32)
			want := stockMXFP8Decode(e, x, ids, scores)
			got := e.combineSharedMXFP8Q1(x, ids, scores, mxfp8SharedRows)
			if got == nil || got.DType() != mlx.DTypeBFloat16 {
				t.Fatal("shared MXFP8 decode must run and return BF16")
			}
			if err := requireExact("shared BF16 expert result", got, want); err != nil {
				t.Fatal(err)
			}
			// CUDA GatherQMM accepts signed IDs. The shared route table
			// requires unsigned IDs, so the real dispatcher must fall back.
			ids = ids.AsType(mlx.DTypeInt32)
			if e.combineSharedMXFP8Q1(x, ids, scores, mxfp8SharedRows) != nil {
				t.Fatal("shared MXFP8 accepted signed route IDs")
			}
			fallback := e.combine(x, ids, scores, mxfp8SharedRows, false)
			if fallback == nil {
				t.Fatal("stock MXFP8 fallback did not run")
			}
			if err := requireExact("stock fallback", fallback, stockMXFP8Decode(e, x, ids, scores)); err != nil {
				t.Fatal(err)
			}
		})
	})
}

func BenchmarkCUDASharedMXFP8Decode(b *testing.B) {
	for _, variant := range []struct {
		name string
		run  func(routedExperts, *mlx.Array, *mlx.Array, *mlx.Array) *mlx.Array
	}{
		{"stock", stockMXFP8Decode},
		{"shared", func(e routedExperts, x, ids, scores *mlx.Array) *mlx.Array {
			return e.combineSharedMXFP8Q1(x, ids, scores, mxfp8SharedRows)
		}},
	} {
		b.Run(variant.name, func(b *testing.B) {
			benchmarkInklingKernel(b, "requires SM121 CUDA", supportsSharedMXFP8Test, func() func() *mlx.Array {
				e, x, ids, scores := sharedMXFP8Fixture(32)
				return func() *mlx.Array { return variant.run(e, x, ids, scores) }
			})
		})
	}
}

func supportsSharedMXFP8Test() bool {
	return mlx.CUDAIsAvailable() && mlx.KernelArchitecture() == "sm_121"
}

func stockMXFP8Decode(e routedExperts, x, ids, scores *mlx.Array) *mlx.Array {
	weighted := e.gateUpInput(x, ids, nil, scores, false)
	down := e.Down.project(weighted, ids, nil, false).Squeeze(2).AsType(mlx.DTypeFloat32)
	return mlx.Sum(down, 1, false).AsType(x.DType())
}

func sharedMXFP8Fixture(experts int) (routedExperts, *mlx.Array, *mlx.Array, *mlx.Array) {
	const rows, topK, width = mxfp8SharedRows, mxfp8SharedTopK, mxfp8SharedWidth
	const rowStride = 128
	routeIDs := testExpertRoutes(experts)
	ids := make([]uint32, rows*rowStride)
	for row := range rows {
		for slot := range topK {
			ids[row*rowStride+slot] = uint32(routeIDs[row*topK+slot])
		}
	}
	routes := mlx.FromValues(ids, rows, rowStride).Slice(mlx.Slice(), mlx.Slice(0, topK))
	rng := rand.New(rand.NewPCG(10247, 121))
	x := draftTestValues(rng, 0.64, rows, width)
	values := make([]float32, rows*topK)
	for i := range values {
		values[i] = 0.037 + 0.22*rng.Float32()
	}
	e := routedExperts{GateUp: sharedMXFP8TestBank(width, 7), Down: sharedMXFP8TestBank(width/2, 29), topK: topK, gateCap: 5, upCap: 6}
	return e, x, routes, mlx.FromValues(values, rows, topK)
}

func sharedMXFP8TestBank(width int, phase uint32) expertBank {
	const experts, columns = 128, mxfp8SharedWidth
	expert := mlx.Arange(0, experts, 1, mlx.DTypeUint32).Reshape(experts, 1, 1)
	column := mlx.Arange(0, columns, 1, mlx.DTypeUint32).Reshape(1, columns, 1)
	offset := expert.Multiply(uint32Scalar(37)).Add(column.Multiply(uint32Scalar(11))).Add(uint32Scalar(phase))
	word := mlx.Arange(0, float64(width/4), 1, mlx.DTypeUint32).Reshape(1, 1, width/4)
	code := word.Multiply(uint32Scalar(0x54e1136d)).BitwiseAnd(uint32Scalar(0x87078707)).Add(uint32Scalar(0x30404a39))
	weight := code.Add(offset.BitwiseAnd(uint32Scalar(7)).Multiply(uint32Scalar(0x01010101)))
	block := mlx.Arange(0, float64(width/32), 1, mlx.DTypeUint32).Reshape(1, 1, width/32)
	scales := offset.Add(block).BitwiseAnd(uint32Scalar(7)).Add(uint32Scalar(117)).AsType(mlx.DTypeUint8)
	return expertBank{Weight: weight, BlockScales: scales}
}
