package mlxrunner

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func TestBatchSchedulerGroundingDispatch(t *testing.T) {
	for _, tc := range []struct {
		name          string
		groundingSlot int
		cacheError    bool
	}{
		{name: "grounding first", groundingSlot: 0},
		{name: "grounding middle", groundingSlot: 1},
		{name: "grounding last", groundingSlot: 2},
		{name: "mixed cache error", groundingSlot: 0, cacheError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				tok := newTestTokenizer(t, []int32{7})
				m := &groundingTestModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), contextLength: 4096}
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 3)}
				defer closeGroundingScheduler(s)
				for i := range s.slots {
					req := documentRequest(t, []int32{int32(i + 1)}, 20)
					req.JSONDocument = i == tc.groundingSlot
					if req.JSONDocument {
						req.Prompt = "0[img-0]1"
						req.Media = []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte{1}}}
						if err := r.Prepare(&req); err != nil {
							t.Fatal(err)
						}
					}
					if tc.cacheError && i == 2 {
						cs := []cache.Cache{cache.NewRotatingKVCache(8)}
						s.slots[i] = &batchSlot{id: i, targets: cs, cache: newPrefixCache(cs)}
					}
					mlx.Scoped(func() { s.admitGeneration(req, i) })
				}
				// Finish one prefill per step, so every row can join the next decode.
				for range len(s.slots) {
					mlx.Scoped(func() { s.step() })
				}
				if tc.cacheError {
					for i, slot := range s.slots {
						if slot.request == nil || !slot.request.finished {
							t.Fatalf("row %d was not finished by the cohort error", i)
						}
						responses := slot.request.responses
						if len(responses) == 0 || responses[len(responses)-1].Error == nil || !strings.Contains(responses[len(responses)-1].Error.Error(), "incompatible") {
							t.Fatalf("row %d lost the cache error: %+v", i, responses)
						}
					}
					if m.state.closed != 1 || m.state.documentCalled {
						t.Fatalf("failed grounding: closed=%d document=%t", m.state.closed, m.state.documentCalled)
					}
					return
				}
				m.batches = nil
				before := make([]int, len(s.slots))
				for i, slot := range s.slots {
					before[i] = slot.request.output.generated
				}
				mlx.Scoped(func() { s.step() })
				if !slices.Equal(m.batches, []int{1, 2}) {
					t.Fatalf("forward batch order = %v, want grounding then ordinary batch", m.batches)
				}
				for i, slot := range s.slots {
					if slot.request.output.generated != before[i]+1 {
						t.Fatalf("row %d did not advance exactly once", i)
					}
				}
			})
		})
	}
}

func TestBatchSchedulerGroundingKeepsSharedDrafting(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		tok := newTestTokenizer(t, []int32{7})
		m := &groundingTestModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), contextLength: 4096}
		r.cache = newPrefixCache(m.NewCaches())
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{}, r.cache.caches, nil)
		defer r.cache.close()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer closeGroundingScheduler(s)
		grounded := documentRequest(t, nil, 20)
		grounded.Prompt = "0[img-0]1"
		grounded.Media = []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte{1}}}
		if err := r.Prepare(&grounded); err != nil {
			t.Fatal(err)
		}
		ordinary := documentRequest(t, []int32{1}, 20)
		ordinary.JSONDocument = false
		mlx.Scoped(func() {
			s.admitGeneration(grounded, 0)
			s.admitGeneration(ordinary, 1)
		})
		for range 2 {
			mlx.Scoped(func() { s.step() })
		}
		// The ordinary row is not running alone just because it is the only
		// row left after grounding dispatch. Keep its shared depth controller.
		if s.drafting.depths[draftBatchSize{rows: 1, drafting: 1}] == nil {
			t.Fatal("grounding peer was excluded from the active-request count")
		}
	})
}

// dispatchBenchmarkDecoder excludes model work from the dispatch measurement.
type dispatchBenchmarkDecoder struct{}

func (dispatchBenchmarkDecoder) next(int) ([]sample.Result, error) { return nil, nil }
func (dispatchBenchmarkDecoder) drain() ([]sample.Result, int, error) {
	return nil, 0, nil
}
func (dispatchBenchmarkDecoder) close()   {}
func (dispatchBenchmarkDecoder) discard() {}

func BenchmarkBatchSchedulerOrdinaryDispatch(b *testing.B) {
	for _, wholeStep := range []bool{false, true} {
		b.Run(fmt.Sprintf("whole_step=%t", wholeStep), func(b *testing.B) {
			s := &batchScheduler{r: &Runner{}, slots: []*batchSlot{{request: &batchRequest{
				request: request{Ctx: context.Background()},
				decoder: dispatchBenchmarkDecoder{},
				output:  &generationOutput{limit: 100},
			}}}}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if wholeStep {
					s.step()
				} else if err := s.decode(s.slots, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
