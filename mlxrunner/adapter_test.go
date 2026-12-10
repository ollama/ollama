package mlxrunner

import (
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/lora"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// Reading the first cached value makes a prefix borrowed from another adapter
// change every subsequent prediction.
type adapterTestModel struct {
	schedulingModel
	value *lora.Factors
}

func (m *adapterTestModel) AdapterLayout() lora.Layout {
	return lora.Layout{"value": {Input: 1, Output: mtpTestVocab}}
}

func (m *adapterTestModel) WithAdapter(f map[string]*lora.Factors) model.Model {
	view := *m
	view.value = f["value"]
	return &view
}

func (m *adapterTestModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	n := int32(b.InputIDs.Dim(1))
	x := mlx.BroadcastTo(mlx.FromValue(float32(1)), 1, n, 1)
	base := mlx.FromValues([]float32{1, 0, 0, 0, 0, 0, 0, 0}, 1, 1, mtpTestVocab)
	values := m.value.Add(mlx.BroadcastTo(base, 1, n, mtpTestVocab), x)
	history := cs[0].(cache.Attention).Update(b, x.ExpandDims(1), values.ExpandDims(1))
	first := history.V().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1), mlx.Slice()).Squeeze(1)
	out := mlx.BroadcastTo(first, 1, n, mtpTestVocab)
	return out, out
}

func TestLoRARequestIsolation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	disk := t.TempDir()
	ctx := t.Context()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTestTokenizer(t, []int32{7})
			m := &adapterTestModel{}
			m.tok = tok
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), contextLength: 4096, parallel: 2}
			defer r.Sampler.Free()
			s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
			defer func() {
				if s.snapshotTimer != nil {
					s.snapshotTimer.Stop()
				}
				if s.memory != nil {
					s.memory.Close()
				}
				for _, slot := range s.slots {
					if slot != nil {
						slot.cache.close()
						slot.releaseAdapter(r.checkpoints)
					}
				}
				r.checkpoints.close()
			}()

			makeAdapter := func(rank, axis int, dtype mlx.DType) manifest.AdapterRef {
				cfg, err := manifest.NewLayer(strings.NewReader(fmt.Sprintf(`{"peft_type":"LORA","r":%d,"lora_alpha":%d,"target_modules":["value"]}`, rank, 2*rank)), manifest.MediaTypePEFTConfig)
				if err != nil {
					t.Fatal(err)
				}
				a, b := make([]float32, rank), make([]float32, rank*mtpTestVocab)
				a[0], b[axis*rank] = 1, 1
				const prefix = "base_model.model.value.lora_"
				path := fmt.Sprintf("%s/%d.safetensors", dir, rank)
				err = mlx.SaveSafetensors(path, map[string]*mlx.Array{
					prefix + "A.weight": mlx.FromValues(a, rank, 1).AsType(dtype),
					prefix + "B.weight": mlx.FromValues(b, mtpTestVocab, rank).AsType(dtype),
				})
				if err != nil {
					t.Fatal(err)
				}
				weights, err := manifest.NewLayerFromFile(path, manifest.MediaTypePEFTAdapter)
				if err != nil {
					t.Fatal(err)
				}
				return manifest.AdapterRef{Config: cfg.Digest, Weights: weights.Digest}
			}
			a := makeAdapter(2, 1, mlx.DTypeFloat16)
			b := makeAdapter(3, 2, mlx.DTypeBFloat16)

			type trace struct {
				text              string
				probs             []llm.Logprob
				drafted, accepted int
				restored          bool
			}
			logprobs := sample.Options{Temperature: 0, Logprobs: true, TopLogprobs: 3}
			run := func(opts sample.Options, refs ...manifest.AdapterRef) []trace {
				t.Helper()
				results := make([]trace, len(refs))
				var requests []*batchRequest
				for i, ref := range refs {
					req := request{
						Ctx:               ctx,
						Tokens:            make([]int32, 300),
						Responses:         make(chan CompletionResponse, 16),
						CompletionRequest: CompletionRequest{Adapter: ref, Options: api.Options{NumPredict: 6}},
						SamplerOpts:       opts,
					}
					mlx.Scoped(func() {
						index := s.selectSlot(req)
						if !s.admit(req) {
							t.Fatal("failed to admit adapter request")
						}
						results[i].restored = s.slots[index].request.restore != nil
						requests = append(requests, s.slots[index].request)
					})
				}
				for i := 0; i < 40 && slices.ContainsFunc(s.slots, func(slot *batchSlot) bool { return slot != nil && slot.busy() }); i++ {
					mlx.Scoped(func() { s.step() })
				}
				for i, req := range requests {
					got := &results[i]
					var done bool
					if req.spec != nil {
						got.drafted, got.accepted = req.spec.stats.drafted, req.spec.stats.accepted
					}
					for len(req.request.Responses) > 0 {
						resp := <-req.request.Responses
						if resp.Error != nil {
							t.Fatal(resp.Error)
						}
						got.text += resp.Content
						got.probs = append(got.probs, resp.Logprobs...)
						done = resp.Done
					}
					if !done || opts.Logprobs && (len(got.probs) != 6 || len(got.probs[0].TopLogprobs) != opts.TopLogprobs) {
						t.Fatalf("incomplete generation: %+v", got)
					}
				}
				return results
			}
			base := manifest.AdapterRef{}
			isolated := make(map[manifest.AdapterRef]trace)
			for _, tc := range []struct {
				ref  manifest.AdapterRef
				text string
			}{{a, "111111"}, {b, "222222"}, {base, "000000"}} {
				got := run(logprobs, tc.ref)[0]
				if got.text != tc.text {
					t.Fatalf("got %q, want %q", got.text, tc.text)
				}
				isolated[tc.ref] = got
			}
			for _, refs := range [][]manifest.AdapterRef{{a, b}, {a, a}, {base, a}, {b, base}} {
				for i, got := range run(logprobs, refs...) {
					if want := isolated[refs[i]]; !reflect.DeepEqual(got, want) {
						t.Fatalf("overlapping request %d for %v differs from isolated result: got %+v, want %+v", i, refs[i], got, want)
					}
				}
			}

			// Disk reuse requires both the weights and the scaling config to match.
			rescaled, err := manifest.NewLayer(strings.NewReader(`{"peft_type":"LORA","r":2,"lora_alpha":1,"target_modules":["value"]}`), manifest.MediaTypePEFTConfig)
			if err != nil {
				t.Fatal(err)
			}
			otherWeights := makeAdapter(2, 2, mlx.DTypeFloat16)
			checkDisk := func(ref manifest.AdapterRef, wantRestore bool) {
				for j, slot := range s.slots {
					if slot != nil {
						slot.cache.close()
						slot.releaseAdapter(r.checkpoints)
						s.slots[j] = nil
					}
				}
				got := run(logprobs, ref)[0]
				if got.restored != wantRestore {
					t.Fatalf("disk restore for ref %v = %v, want %v", ref, got.restored, wantRestore)
				}
				if ref == a && (got.text != isolated[a].text || !reflect.DeepEqual(got.probs, isolated[a].probs)) {
					t.Fatal("checkpointed generation changed adapted logits")
				}
			}
			// Load a different tag first after the restart.
			checkpoints := func(launch manifest.AdapterRef) *runnerCheckpoints {
				m := manifest.Manifest{Layers: []manifest.Layer{
					{MediaType: manifest.MediaTypeImageTensor, Digest: "base"},
					{MediaType: manifest.MediaTypePEFTConfig, Digest: launch.Config},
					{MediaType: manifest.MediaTypePEFTAdapter, Digest: launch.Weights},
				}}
				p := testRunnerCheckpoints(disk)
				p.baseKey = m.MLXBaseKey(nil)
				return p
			}
			r.checkpoints = checkpoints(a)
			checkDisk(a, false)
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			r.checkpoints.close()
			r.checkpoints = checkpoints(b)
			checkDisk(base, false)
			checkDisk(manifest.AdapterRef{Config: rescaled.Digest, Weights: a.Weights}, false)
			checkDisk(otherWeights, false)
			checkDisk(a, true)

			// Only the last slot releasing A may close its disk lease.
			run(logprobs, a, a)
			store := r.checkpoints.open(s.slots[0].cache)
			for i, wantStores := range []int{2, 1} {
				if err := s.prepareSlot(i, request{}); err != nil {
					t.Fatal(err)
				}
				wantLive := i == 0
				if gotLive := store.store.lease != nil; gotLive != wantLive {
					t.Fatalf("after releasing slot %d, adapter store lease held = %v", i, gotLive)
				}
				if got := len(r.checkpoints.stores); got != wantStores {
					t.Fatalf("after releasing slot %d, have %d stores, want %d", i, got, wantStores)
				}
			}
			for _, q := range r.checkpoints.pending {
				if q.cache.adapter != base {
					t.Fatal("queued checkpoint retained an evicted adapter")
				}
			}

			// The shared draft always proposes 1. Only A should accept it.
			r.checkpoints.close()
			r.checkpoints = nil
			draft := &fakeBlockDraft{blockSize: 8, maskToken: 7, predict: map[int32]int32{0: 1, 1: 1, 2: 1}}
			r.cache = newPrefixCache(m.NewCaches())
			r.spec = newSpeculation(r, pipelineSlot, &vocabularyBlockSelector{&selectedBlockDraft{draft}}, r.cache.caches, nil)
			defer r.cache.close()
			got := run(sample.Options{}, a, b)
			if got[0].text != isolated[a].text || got[0].accepted == 0 {
				t.Fatalf("adapter A did not accept matching draft tokens: %+v", got[0])
			}
			if got[1].text != isolated[b].text || got[1].drafted == 0 || got[1].accepted != 0 {
				t.Fatalf("adapter B did not reject mismatched draft tokens: %+v", got[1])
			}
			if got := run(logprobs, b, a); !reflect.DeepEqual(got, []trace{isolated[b], isolated[a]}) {
				t.Fatal("logprobs changed or proposals continued after switching back to plain decode")
			}
		})
	})
}
