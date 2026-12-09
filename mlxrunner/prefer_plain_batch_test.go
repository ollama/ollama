package mlxrunner

import (
	"context"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/sample"
)

type preferPlainTestTarget struct{ *schedulingModel }

func (*preferPlainTestTarget) PreferPlainDecodeBatch() bool { return true }

func TestPreferPlainBatchReturnsToFixedDrafts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		predict := map[int32]int32{0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		tok := newTestTokenizer(t, []int32{7})
		m := &preferPlainTestTarget{&schedulingModel{fakeMTPModel: fakeMTPModel{predict: predict, tok: tok}}}
		r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2}
		r.cache = newPrefixCache(m.NewCaches())
		draft := &selectedBlockDraft{&fakeBlockDraft{predict: predict, blockSize: 8, maskToken: 7}}
		r.spec = newSpeculation(r, pipelineSlot, draft, r.cache.caches, nil)
		if !r.spec.preferPlainBatches || r.spec.depth.block {
			t.Fatal("the fixed selector did not select the model's batch preference")
		}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer func() {
			for _, slot := range s.slots {
				if slot == nil {
					continue
				}
				if slot.request != nil {
					s.finish(slot, context.Canceled)
				}
				slot.cache.close()
			}
			r.cache.close()
			r.Sampler.Free()
		}()
		admit := func(seed int32, count int) *batchRequest {
			req := request{
				Ctx: context.Background(), Tokens: []int32{0, 0, seed}, Responses: make(chan CompletionResponse, 128),
				CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: count}},
				SamplerOpts:       sample.Options{Temperature: 1, UseSeed: true, Seed: int(seed)},
			}
			var slot int
			mlx.Scoped(func() {
				slot = s.selectSlot(req)
				s.admitGeneration(req, slot)
			})
			return s.slots[slot].request
		}
		step := func() { mlx.Scoped(func() { s.step() }) }
		first := admit(1, 24)
		for range 5 {
			if first.spec.stats.drafted > 0 {
				break
			}
			step()
		}
		if first.spec.stats.drafted == 0 || !first.spec.fixedDepth || first.spec.limit != dflash2Depth {
			t.Fatal("the isolated request did not retain fixed drafting")
		}
		second := admit(4, 64)
		start := len(m.forwards)
		for range 5 {
			if second.decoder != nil {
				break
			}
			step()
		}
		if second.decoder == nil || first.finished {
			t.Fatal("both requests must be ready for the decode transition")
		}
		mlx.Scoped(func() {
			// Let the only ready request drain its plain sample and start a draft.
			for range 2 {
				if err := s.decode(s.slots[:1], 2); err != nil {
					t.Fatal(err)
				}
				if len(s.pending) != 0 {
					break
				}
			}
			if len(s.pending) != 1 {
				t.Fatal("the single ready request did not file a draft round")
			}
			before := first.spec.stats.drafted
			if err := s.decode(s.slots, 2); err != nil {
				t.Fatal(err)
			}
			if len(s.pending) != 0 || first.spec.stats.drafted <= before {
				t.Fatal("the pending draft round was not verified before plain decode")
			}
		})
		for range 48 {
			if first.finished {
				break
			}
			step()
		}
		if !first.finished || second.finished {
			t.Fatal("expected the shorter request to finish while its peer remains active")
		}
		ordinary := 0
		for i, call := range m.forwards[start:] {
			if m.batches[start+i] == 2 && call.n > 1 {
				t.Fatal("the opted-in cohort entered multi-token verification")
			}
			if m.batches[start+i] == 2 && call.n == 1 {
				ordinary++
			}
		}
		if ordinary == 0 {
			t.Fatal("the ordinary two-request forward was not exercised")
		}
		before := second.spec.stats.drafted
		for range 8 {
			if second.spec.stats.drafted > before {
				break
			}
			step()
		}
		if second.spec.stats.drafted <= before || !second.spec.fixedDepth || second.spec.limit != dflash2Depth {
			t.Fatal("the remaining request did not resume its fixed draft path")
		}
	})
}
