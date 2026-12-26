package mlxrunner

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// groundingTestModel exercises the runner contract without a concrete model implementation.
type groundingTestModel struct {
	schedulingModel
	state *groundingTestState
}

func (m *groundingTestModel) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	return (stubMediaModel{expansion: []int32{2, 2}}).PrepareMedia(segments)
}

func (*groundingTestModel) EncodeMedia(*model.PreparedItem, *mlx.Array) *mlx.Array {
	panic("grounded media must use the request state")
}

func (m *groundingTestModel) NewGrounding(tokens []int32, items []*model.PreparedItem) (model.GroundingState, error) {
	m.state = &groundingTestState{model: m, tokens: slices.Clone(tokens), items: items, scope: mlx.NewScope()}
	return m.state, nil
}

type groundingTestState struct {
	model             *groundingTestModel
	tokens            []int32
	items             []*model.PreparedItem
	scope             *mlx.Scope
	features          *mlx.Array
	prefilled         []int32
	forwarded         []int32
	resolved          []int32
	documented        []int32
	truncated         bool
	documentCalled    bool
	featureAtDocument float32
	closed            int
}

func (g *groundingTestState) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	g.features = mlx.Zeros(mlx.DTypeFloat32, item.Range[1]-item.Range[0], 1).Add(data.Reshape(1, 1))
	g.scope.Attach(g.features)
	return g.features
}

func (g *groundingTestState) CapturePrefill(b *batch.Batch, _ *mlx.Array) error {
	if g.features == nil {
		return fmt.Errorf("grounding prefill did not encode media")
	}
	g.prefilled = append(g.prefilled, b.InputIDs.Ints()...)
	return nil
}

func (g *groundingTestState) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	g.forwarded = append(g.forwarded, b.InputIDs.Ints()...)
	return g.model.Forward(b, caches)
}

func (g *groundingTestState) Logits(token int32, _ *mlx.Array) (*mlx.Array, error) {
	g.resolved = append(g.resolved, token)
	return oneHotLogits([]int32{3}), nil
}

func (g *groundingTestState) Document(ids []int32, truncated bool) (string, error) {
	g.documentCalled = true
	g.documented = slices.Clone(ids)
	g.truncated = truncated
	if g.features != nil {
		g.featureAtDocument = g.features.Floats()[0]
	}
	data, err := json.Marshal(map[string]string{"text": g.model.Tokenizer().Decode(ids)})
	return string(data), err
}

func (g *groundingTestState) Close() {
	g.closed++
	g.scope.Close()
}

func TestGroundingInterfaceLifecycle(t *testing.T) {
	for _, image := range []bool{false, true} {
		t.Run(fmt.Sprintf("image=%t", image), func(t *testing.T) {
			ctx := t.Context()
			mlxtest.Run(t, func(t *mlxtest.T) {
				tok := newTestTokenizer(t, []int32{7})
				m := &groundingTestModel{schedulingModel: schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), contextLength: 4096}
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
				defer closeGroundingScheduler(s)
				req := request{
					Ctx: ctx, Responses: make(chan CompletionResponse, 16),
					CompletionRequest: CompletionRequest{Prompt: "01", JSONDocument: true, Options: api.Options{NumPredict: 2}},
					SamplerOpts:       sample.Options{Temperature: 0},
				}
				if image {
					req.Prompt = "0[img-0]1"
					req.Media = []llm.MediaData{{ID: 0, Kind: llm.MediaKindImage, Data: []byte{1}}}
				}
				if err := r.Prepare(&req); err != nil {
					t.Fatalf("Prepare rejected a grounding-capable model: %v", err)
				}
				mlx.Scoped(func() { s.admitGeneration(req, 0) })
				if s.slots[0].request == nil || m.state == nil {
					t.Fatal("grounding-capable model was not admitted")
				}
				state := m.state
				if !slices.Equal(state.tokens, req.Tokens) || len(state.items) != len(req.MediaItems) {
					t.Fatal("grounding factory received different prompt data")
				}
				if image && state.items[0] != req.MediaItems[0].item {
					t.Fatal("grounding factory received a different media item")
				}
				var content strings.Builder
				var final CompletionResponse
				for range 12 {
					mlx.Scoped(func() { s.step() })
					for len(req.Responses) > 0 {
						response := <-req.Responses
						if response.Error != nil {
							t.Fatal(response.Error)
						}
						if response.Content != "" && !state.documentCalled {
							t.Fatal("grounding response leaked provisional content")
						}
						content.WriteString(response.Content)
						if response.Done {
							final = response
						}
					}
					if final.Done {
						break
					}
				}
				want := []int32{1, 1}
				if image {
					want = []int32{3, 3}
					if !slices.Equal(state.prefilled, []int32{0, 2, 2}) ||
						!slices.Equal(state.forwarded, []int32{1, 3, 3}) ||
						!slices.Equal(state.resolved, state.forwarded) || state.featureAtDocument != 1 {
						t.Fatalf("grounding hooks: prefill=%v forward=%v resolve=%v feature=%v", state.prefilled, state.forwarded, state.resolved, state.featureAtDocument)
					}
				}
				if !final.Done || final.EvalCount != 2 || !state.truncated || state.closed != 1 || !slices.Equal(state.documented, want) {
					t.Fatalf("grounding completion: final=%+v ids=%v truncated=%t closed=%d", final, state.documented, state.truncated, state.closed)
				}
				if want := fmt.Sprintf(`{"text":%q}`, tok.Decode(want)); content.String() != want {
					t.Fatalf("content = %q, want %q", content.String(), want)
				}
			})
		})
	}
}
