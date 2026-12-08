package inkling2

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// With the selection kernel declined, topKValues takes its argsort path and
// returns the same result.
func TestTopKValuesDeclinesToSort(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		const rows, n, k = 3, 5000, 40
		x := patternArray(mlx.DTypeBFloat16, []int{rows, n}, 0, 0.01, 7919, 4099)
		wantValues, wantIndices := topKValues(x, k)
		if v, _ := topKFast(x, k); v == nil {
			t.Fatal("selection kernel did not take the test shape")
		}
		mlx.Eval(wantValues, wantIndices)

		saved := topKSelectKernel
		topKSelectKernel = unavailableKernel()
		defer func() { topKSelectKernel = saved }()
		if v, i := topKFast(x, k); v != nil || i != nil {
			t.Fatal("topKFast returned output with its kernel unavailable")
		}
		gotValues, gotIndices := topKValues(x, k)
		mlx.Eval(gotValues, gotIndices)
		if !slices.Equal(gotIndices.Ints(), wantIndices.Ints()) || !slices.Equal(gotValues.Floats(), wantValues.Floats()) {
			t.Fatal("declined top-k differs from the selection kernel")
		}
	})
}

// Each head kernel returns nil when declined. UnembedTopK then returns nil for
// row counts whose plan uses the kernel, and is unchanged for the rest.
func TestTwoStageHeadDeclines(t *testing.T) {
	withMLXThread(t, func(t *mlxtest.T) {
		requireMetal(t)
		rng := rand.New(rand.NewPCG(107, 109))
		const vocab, width, logitCap, k = 2048, 256, 30, 40
		m := &targetModel{
			config:      textConfig{LogitCap: logitCap},
			ShortOutput: nn.NewLinear(draftTestValues(rng, 0.5, vocab, width), nil),
		}
		m.Head4 = newDraftProjection(draftVocabularyBits, m.ShortOutput.Weight)
		arch := mlx.KernelArchitecture()
		hidden := map[int]*mlx.Array{}
		want := map[int]*mlx.Array{}
		for _, rows := range []int{1, 2, 4, 8, 16, 32} {
			// twoStageHead serves at most shortTargetRows positions per request.
			requests := max(1, rows/shortTargetRows)
			hidden[rows] = draftTestValues(rng, 1, requests, rows/requests, width)
			if headPlan(rows, arch) != "" {
				want[rows] = m.UnembedTopK(hidden[rows], k)
				if want[rows] == nil {
					t.Fatalf("two-stage head did not serve %d rows", rows)
				}
				mlx.Eval(want[rows])
			}
		}
		x, h := hidden[1].Reshape(1, width), m.Head4

		for _, c := range []struct {
			name   string
			kernel **mlx.Kernel
			// plan is the head plan that uses the kernel; "" means every plan.
			plan   string
			launch func() *mlx.Array
		}{
			{"scalar scorer", &head4Kernel, "scalar", func() *mlx.Array {
				return head4Scores(x, h.Weight, h.Scales, h.Biases, draftGroupSize)
			}},
			{"lane scorer", &head4LaneKernel, "lane", func() *mlx.Array {
				return head4LaneScores(x, h.Weight, h.Scales, h.Biases)
			}},
			{"rescore", &headRescoreKernel, "", func() *mlx.Array {
				return headRescore(mlx.Zeros(mlx.DTypeFloat32, 1, vocab), mlx.Zeros(mlx.DTypeFloat32, 1), x, m.ShortOutput.Weight, logitCap)
			}},
		} {
			func() {
				saved := *c.kernel
				*c.kernel = unavailableKernel()
				defer func() { *c.kernel = saved }()
				if c.launch() != nil {
					t.Fatalf("%s returned output with its kernel unavailable", c.name)
				}
				for rows, ref := range want {
					got := m.UnembedTopK(hidden[rows], k)
					if c.plan == "" || c.plan == headPlan(rows, arch) {
						if got != nil {
							t.Fatalf("%s declined: %d rows still served by the two-stage head", c.name, rows)
						}
						continue
					}
					if got == nil {
						t.Fatalf("%s declined: %d rows, which do not use it, were not served", c.name, rows)
					}
					mlx.Eval(got)
					if !slices.Equal(got.Floats(), ref.Floats()) {
						t.Fatalf("%s declined: %d rows differ from the undeclined head", c.name, rows)
					}
				}
			}()
		}
	})
}
