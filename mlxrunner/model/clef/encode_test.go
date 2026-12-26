package clef

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

type scoringBackbone struct {
	model.Model
	tok *tokenizer.Tokenizer
}

func (m scoringBackbone) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (scoringBackbone) MaxContextLength() int             { return 64 }

func TestLegacyClefAcceptsFlatBackboneConfig(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := &model.Root{Manifest: &manifest.Manifest{}}
	for name, data := range map[string]string{
		"config.json": `{
			"architectures":["ClefForDecision"],"model_type":"qwen3_5","hidden_size":8,
			"num_hidden_layers":1,"num_attention_heads":1,"layer_types":["full_attention"],
			"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":32,"linear_value_head_dim":32
		}`,
		"joint_head_config.json": `{"hidden_size":8,"width":8,"heads":1,"feedforward":8,"routing_layers":1,"layers":1}`,
		"tokenizer.json":         `{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}`,
	} {
		layer, err := manifest.NewLayer(strings.NewReader(data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		root.Manifest.Layers = append(root.Manifest.Layers, layer)
	}
	target, err := model.New(root)
	if err != nil {
		t.Fatal(err)
	}
	// The loader initializes an attached DFlash draft before it enters scoring.
	if _, ok := target.(interface {
		TokenEmbeddings(*mlx.Array) *mlx.Array
		RawLogits(*mlx.Array) *mlx.Array
		SetAuxHiddenLayers([]int)
		NumLayers() int
	}); !ok {
		t.Fatal("legacy Clef no longer exposes the DFlash target methods")
	}
}

func TestPrepareScoreStatePrefix(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	input := llm.ScoreRequest{
		MaxTokens: 64,
		Segments:  []string{"x", "xx", "x", "x", "x"},
		Fields:    []llm.ScoreField{{Type: 0, Question: [2]int{2, 3}, Options: [][2]int{{3, 4}, {4, 5}}}},
	}
	for _, tc := range []struct {
		name  string
		align bool
		want  int
	}{
		{name: "legacy", want: 0},
		{name: "aligned", align: true, want: 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backbone := scoringBackbone{tok: tok}
			m := &Model{Model: backbone, clef2: tc.align}
			plan, err := m.PrepareScore(t.Context(), input)
			if err != nil {
				t.Fatal(err)
			}
			if got := plan.prepared.ScorePrefix; got != tc.want {
				t.Fatalf("score prefix = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestEncodeContextLimit(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	// The prefix includes the expanded image tokens, not just the text prefix.
	prefix := []int32{100, 101, 101, 101, 102}
	input := llm.ScoreRequest{
		MaxTokens: 12,
		Segments:  []string{"prefix", "xxx", "xx", "x", "x"},
		Fields:    []llm.ScoreField{{Type: 0, Question: [2]int{2, 3}, Options: [][2]int{{3, 4}, {4, 5}}}},
	}
	got, err := encode(tok, input, prefix)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int32{100, 101, 101, 101, 102, 0, 0, 0, 0, 0, 0, 0}; !slices.Equal(got.ids, want) {
		t.Fatalf("tokens = %v, want %v", got.ids, want)
	}
	q := got.questions[0]
	if q.instruction != (tokenSpan{8, 10}) || !slices.Equal(q.options, []tokenSpan{{10, 11}, {11, 12}}) {
		t.Fatalf("schema spans shifted incorrectly: %+v", q)
	}
	for _, tc := range []struct {
		name   string
		state  string
		prefix []int32
		limit  int
	}{
		{"state one token over", "xxxx", prefix, 12},
		{"long state", strings.Repeat("x", 100), prefix, 12},
		{"prefix and schema over", "", prefix, 8},
		{"expanded image prefix over", "xxx", []int32{100, 101, 101, 101, 101, 102}, 12},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input.Segments[1], input.MaxTokens = tc.state, tc.limit
			got, err := encode(tok, input, tc.prefix)
			if err == nil || !strings.Contains(err.Error(), "context limit is") || len(got.ids) != 0 || len(got.questions) != 0 {
				t.Fatalf("encode = %+v, %v; want context rejection without a partial record", got, err)
			}
		})
	}
}

func TestEncodeRejectsInvalidSpan(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, bounds := range [][2]int{{-1, 2}, {0, 1}, {2, 2}, {2, 7}, {5, 6}} {
		input := llm.ScoreRequest{
			MaxTokens: 32,
			Segments:  []string{"prefix", "state", "x", "x", "x", ""},
			Fields:    []llm.ScoreField{{Question: bounds, Options: [][2]int{{3, 4}, {4, 5}}}},
		}
		if _, err := encode(tok, input, []int32{100}); err == nil {
			t.Errorf("accepted invalid or empty span %v", bounds)
		}
	}
}
