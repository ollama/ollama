package inkling2

// The selection top-k against the sort-based reference order.

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestTopKSelect(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		cases := []struct {
			name    string
			rows, n int
			k       int
			ties    bool
			dtype   mlx.DType
		}{
			{"vocab fp32", 4, 201024, 40, false, mlx.DTypeFloat32},
			{"vocab fp32 ties", 4, 201024, 40, true, mlx.DTypeFloat32},
			{"vocab bf16", 1, 201024, 40, false, mlx.DTypeBFloat16},
			{"vocab bf16 rows", 8, 201024, 40, false, mlx.DTypeBFloat16},
			{"odd n k1", 3, 5000, 1, false, mlx.DTypeFloat32},
			{"odd n k64", 2, 70001, 64, true, mlx.DTypeFloat32},
			{"short", 2, 3000, 40, false, mlx.DTypeFloat32},
		}
		for _, c := range cases {
			// The sort-based top-k mlx.TopKIndices runs, as it was before
			// the selection kernel existed.
			x := mlx.MulScalar(mlx.Sin(mlx.MulScalar(mlx.Arange(0, float64(c.rows*c.n), 1, mlx.DTypeFloat32), 0.37)), 12)
			if c.ties {
				x = mlx.MulScalar(x, 2).AsType(mlx.DTypeInt32).AsType(mlx.DTypeFloat32)
			}
			x = x.AsType(c.dtype).Reshape(c.rows, c.n)
			mlx.Eval(x)
			mlx.Scoped(func() {
				_, got := topKFast(x, c.k)
				if got == nil {
					t.Fatalf("%s: selection kernel declined", c.name)
				}
				want := mlx.TopKIndices(x, c.k)
				mlx.Eval(got, want)
				gotIDs, wantIDs := got.Ints(), want.Ints()
				if !slices.Equal(gotIDs, wantIDs) {
					i := 0
					for i < len(gotIDs) && i < len(wantIDs) && gotIDs[i] == wantIDs[i] {
						i++
					}
					t.Errorf("%s: order differs at %d (got %v... want %v...)", c.name, i,
						gotIDs[:min(len(gotIDs), 12)], wantIDs[:min(len(wantIDs), 12)])
				} else {
					t.Logf("%s: identical (%d indices)", c.name, len(gotIDs))
				}
			})
		}
	})
}

// topKValues against a per-row Go reference: value descending, index
// ascending on ties, on the selection kernel and the graph fallback alike,
// plus the k range it rejects.
func TestTopKValues(t *testing.T) {
	mlxtest.SkipHeavy(t)
	withMLXThread(t, func(t *mlxtest.T) {
		cases := []struct {
			name       string
			rows, n, k int
			ties       bool
			dtype      mlx.DType
		}{
			{"small", 3, 100, 5, false, mlx.DTypeFloat32},
			{"ties", 4, 1000, 8, true, mlx.DTypeFloat32},
			{"bf16", 2, 1000, 40, false, mlx.DTypeBFloat16},
			{"odd n k1", 3, 997, 1, false, mlx.DTypeFloat32},
			{"k64 ties", 2, 5000, 64, true, mlx.DTypeFloat32},
			{"k above 64 takes the sort", 2, 5000, 100, false, mlx.DTypeFloat32},
			{"vocab", 4, 201024, 40, false, mlx.DTypeFloat32},
		}
		for _, c := range cases {
			x := mlx.MulScalar(mlx.Sin(mlx.MulScalar(mlx.Arange(0, float64(c.rows*c.n), 1, mlx.DTypeFloat32), 0.37)), 12)
			if c.ties {
				x = mlx.MulScalar(x, 2).AsType(mlx.DTypeInt32).AsType(mlx.DTypeFloat32)
			}
			x = x.AsType(c.dtype).Reshape(c.rows, c.n)
			mlx.Eval(x)
			mlx.Scoped(func() {
				values, indices := topKValues(x, c.k)
				mlx.Eval(values, indices)
				gotValues, gotIndices := values.Floats(), indices.Ints()
				row := x.AsType(mlx.DTypeFloat32).Floats()
				for r := range c.rows {
					order := make([]int, c.n)
					for i := range order {
						order[i] = i
					}
					slices.SortStableFunc(order, func(i, j int) int {
						vi, vj := row[r*c.n+i], row[r*c.n+j]
						if vi != vj {
							if vi > vj {
								return -1
							}
							return 1
						}
						return i - j
					})
					for j := range c.k {
						wi := order[j]
						if gi := gotIndices[r*c.k+j]; gi != int32(wi) || gotValues[r*c.k+j] != row[r*c.n+wi] {
							t.Errorf("%s row %d slot %d: got (%v, %d), want (%v, %d)", c.name, r, j, gotValues[r*c.k+j], gi, row[r*c.n+wi], wi)
							break
						}
					}
				}
			})
		}
		// k outside [1, n) is rejected loudly instead of emitting padding.
		x := mlx.FromValues([]float32{3, 1, 2}, 3)
		for _, k := range []int{0, -1, 3, 4} {
			if !panics(func() { topKValues(x, k) }) {
				t.Errorf("topKValues(k=%d) returned without panicking", k)
			}
		}
	})
}

func panics(fn func()) (panicked bool) {
	defer func() { panicked = recover() != nil }()
	fn()
	return false
}
