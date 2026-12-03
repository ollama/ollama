package mlxrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/molmo3"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func TestDocumentResponsesBoundedFrames(t *testing.T) {
	data, err := json.Marshal(map[string]any{
		"text":        strings.Repeat("\"\\<>&\x00世界🙂", 12000),
		"multi_modal": []any{}, "type": "text",
	})
	if err != nil {
		t.Fatal(err)
	}
	cached := 0
	final := CompletionResponse{
		Done: true, DoneReason: 1, PromptEvalCount: 23,
		PromptEvalCachedCount: &cached, PromptEvalDuration: time.Second,
		EvalCount: 19, EvalDuration: 2 * time.Second,
	}
	responses, err := documentResponses(string(data), final)
	if err != nil {
		t.Fatal(err)
	}
	if len(responses) < 2 {
		t.Fatalf("large document returned %d frames", len(responses))
	}
	var wire bytes.Buffer
	for i, response := range responses {
		if !utf8.ValidString(response.Content) || len(response.Content) > 8<<10 {
			t.Fatalf("frame %d is not bounded UTF-8: %d bytes", i, len(response.Content))
		}
		if response.Done != (i == len(responses)-1) {
			t.Fatalf("frame %d Done = %v", i, response.Done)
		}
		encoded, err := json.Marshal(response)
		if err != nil {
			t.Fatal(err)
		}
		if len(encoded)+1 >= bufio.MaxScanTokenSize {
			t.Fatalf("encoded frame %d exceeds the runner reader: %d bytes", i, len(encoded)+1)
		}
		wire.Write(encoded)
		wire.WriteByte('\n')
	}
	var joined strings.Builder
	scanner := bufio.NewScanner(&wire)
	for scanner.Scan() {
		var response CompletionResponse
		if err := json.Unmarshal(scanner.Bytes(), &response); err != nil {
			t.Fatal(err)
		}
		joined.WriteString(response.Content)
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if joined.String() != string(data) {
		t.Fatal("content changed across bounded runner frames")
	}
	last := responses[len(responses)-1]
	last.Content = ""
	got, _ := json.Marshal(last)
	want, _ := json.Marshal(final)
	if !bytes.Equal(got, want) {
		t.Fatalf("final metrics = %s, want %s", got, want)
	}
}

// schedulerMolmo constructs real Molmo layers with zero residuals and an
// identity embedding, so the LM head selects a known successor for each digit.
func schedulerMolmo(t *testing.T, images bool) *molmo3.Model {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := &model.Root{Manifest: &manifest.Manifest{}}
	for name, data := range map[string]string{
		"config.json":            `{"architectures":["Molmo3ForConditionalGeneration"],"text_config":{"hidden_size":8,"num_hidden_layers":1,"intermediate_size":8,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"vocab_size":136,"rms_norm_eps":0.000001,"max_position_embeddings":8192,"hidden_act":"silu","qk_norm_type":"qwen3","rope_parameters":{"rope_theta":10000,"rope_type":"default"}}}`,
		"tokenizer.json":         `{"model":{"type":"BPE","vocab":{"0":0,"1":1,"2":2,"3":3,"4":4,"5":5,"6":6,"7":7},"merges":[]}}`,
		"generation_config.json": `{"eos_token_id":7}`,
	} {
		if images && name == "config.json" {
			data = strings.TrimSuffix(data, "}") + `,"image_patch_id":120,"image_low_res_id":121,"image_col_id":122,"image_start_token_id":123,"low_res_image_start_token_id":124,"image_end_token_id":125,"point_patch_id":130,"point_subpatch_id":131,"point_loc_id":132,"seg_mask_id":133,"center_patch_id":134,"corresponding_patch_id":135,"point_query_dims":[4,2,1],"subpatch_location_size":4,"subpatch_hidden_size":4,"subpatch_conv_kernel":3,"patch_position_embedding_size":512,"mask_diffusion_steps":2,"pointer_rope_theta":50000,"vision_config":{"hidden_size":8,"intermediate_size":8,"num_hidden_layers":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"num_position_embeddings":729,"patch_size":14,"image_size":[378,378],"num_channels":3,"layer_norm_eps":0.000001,"hidden_act":"gelu_pytorch_tanh","attention_bias":true},"adapter_config":{"vision_feature_layer":[1,0],"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"hidden_size":8,"intermediate_size":8,"text_hidden_size":8,"num_pooling_positions":9,"hidden_act":"silu","attention_bias":true}}`
		}
		layer, err := manifest.NewLayer(strings.NewReader(data), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		root.Manifest.Layers = append(root.Manifest.Layers, layer)
	}
	loaded, err := model.New(root)
	if err != nil {
		t.Fatal(err)
	}
	return loaded.(*molmo3.Model)
}

func loadSchedulerMolmo(m *molmo3.Model) {
	zero := func(o, i int) *nn.Linear { return nn.NewLinear(mlx.Zeros(mlx.DTypeFloat32, o, i), nil) }
	norm := func() *nn.RMSNorm { return nn.NewRMSNorm(mlx.FromValues([]float32{1, 1, 1, 1, 1, 1, 1, 1}, 8), 1e-6) }
	embeddings, head := make([]float32, 136*8), make([]float32, 136*8)
	for i := range 8 {
		embeddings[i*8+i] = 1
		head[((i+1)%8)*8+i] = 1
	}
	m.EmbedTokens = nn.NewEmbedding(mlx.FromValues(embeddings, 136, 8))
	m.LMHead = nn.NewLinear(mlx.FromValues(head, 136, 8), nil)
	m.Norm = norm()
	m.Layers = []*molmo3.Layer{{
		AttentionNorm: norm(), MLPNorm: norm(),
		Attention: &molmo3.Attention{AttProj: zero(24, 8), OProj: zero(8, 8), QNorm: norm(), KNorm: norm()},
		MLP:       &molmo3.MLP{FFProj: zero(16, 8), FFOut: zero(8, 8)},
	}}
}

func documentRequest(t *mlxtest.T, tokens []int32, limit int) request {
	t.Helper()
	req := request{
		Ctx: context.Background(), Tokens: tokens, Responses: make(chan CompletionResponse, 16),
		CompletionRequest: CompletionRequest{JSONDocument: true, Options: api.Options{NumPredict: limit}}, SamplerOpts: sample.Options{Temperature: 0},
	}
	return req
}

func TestMolmoDocumentSchedulerText(t *testing.T) {
	m := schedulerMolmo(t, false)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmo(m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		defer r.Sampler.Free()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		req := documentRequest(t, []int32{0, 1}, 2)
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		defer s.slots[0].cache.close()
		owned := s.slots[0].request
		var content strings.Builder
		var final CompletionResponse
		for range 12 {
			mlx.Scoped(func() { s.step() })
			for len(req.Responses) > 0 {
				res := <-req.Responses
				if res.Error != nil {
					t.Fatal(res.Error)
				}
				if !owned.finished && res.Content != "" {
					t.Fatal("document leaked provisional content")
				}
				content.WriteString(res.Content)
				if res.Done {
					final = res
				}
			}
			if final.Done {
				break
			}
		}
		var document struct {
			Text       string `json:"text"`
			Type       string `json:"type"`
			MultiModal []any  `json:"multi_modal"`
		}
		if err := json.Unmarshal([]byte(content.String()), &document); err != nil {
			t.Fatalf("document content %q: %v", content.String(), err)
		}
		if document.Text != "23" || document.Type != "text" || document.MultiModal == nil {
			t.Fatalf("document = %+v", document)
		}
		if !final.Done || final.EvalCount != 2 || final.PromptEvalCount != 2 {
			t.Fatalf("final = %+v", final)
		}
		if got := fmt.Sprint(owned.session.outputs); got != "[2 3 4]" {
			t.Fatalf("recorded output %s, want emitted tokens plus drained overshoot", got)
		}
	})
}

func TestMolmoDocumentEOSAccounting(t *testing.T) {
	m := schedulerMolmo(t, false)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmo(m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := documentRequest(t, []int32{5}, 10)
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		owner := s.slots[0].request
		for range 8 {
			mlx.Scoped(func() { s.step() })
		}
		var content strings.Builder
		var final CompletionResponse
		for len(req.Responses) > 0 {
			res := <-req.Responses
			if res.Error != nil {
				t.Fatal(res.Error)
			}
			content.WriteString(res.Content)
			if res.Done {
				final = res
			}
		}
		var doc struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal([]byte(content.String()), &doc); err != nil {
			t.Fatal(err)
		}
		if doc.Text != "6" || !final.Done || final.DoneReason != 0 || final.EvalCount != 1 {
			t.Fatalf("EOS accounting: %q %+v", content.String(), final)
		}
		if got := fmt.Sprint(owner.session.outputs); got != "[6 7 0]" {
			t.Fatalf("session outputs = %s, want token, EOS and one drained overshoot", got)
		}
	})
}

func TestMolmoDocumentPrepareGuards(t *testing.T) {
	m := schedulerMolmo(t, false)
	for _, tc := range []struct {
		name     string
		model    model.Model
		logprobs bool
	}{
		{"wrong model", textOnlyModel{}, false}, {"logprobs", m, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Runner{Model: tc.model, Tokenizer: m.Tokenizer(), contextLength: 8192}
			req := &request{CompletionRequest: CompletionRequest{Prompt: "1", JSONDocument: true, Logprobs: tc.logprobs}}
			if err := r.Prepare(req); err == nil {
				t.Fatal("unsupported document request was admitted")
			}
		})
	}
}

func TestMolmoDocumentPrepareIgnoresInactiveTopLogprobs(t *testing.T) {
	m := schedulerMolmo(t, false)
	r := &Runner{Model: m, Tokenizer: m.Tokenizer(), contextLength: 8192}
	req := &request{CompletionRequest: CompletionRequest{Prompt: "1", JSONDocument: true, TopLogprobs: 20, Format: json.RawMessage(`null`)}}
	if err := r.Prepare(req); err != nil {
		t.Fatalf("inactive top_logprobs rejected: %v", err)
	}
	if req.Grammar != nil {
		t.Fatal("null private format compiled a grammar")
	}
}

func TestDocumentSpeculationMaintainsWithoutDrafting(t *testing.T) {
	s := &speculation{drafter: grammarTestDrafter{}, depth: newDepthController()}
	req := request{CompletionRequest: CompletionRequest{JSONDocument: true}}
	session := s.open(req, nil)
	defer session.close()
	if session == nil || session.enabled || session.limit != 0 {
		t.Fatalf("document session must maintain draft caches without proposing: %+v", session)
	}
	ordinary := s.open(request{}, nil)
	defer ordinary.close()
	if !ordinary.enabled {
		t.Fatal("document guard disabled ordinary drafting")
	}
}

func TestDocumentResponsesRejectInvalidUTF8(t *testing.T) {
	if _, err := documentResponses(string([]byte{0xff}), CompletionResponse{Done: true}); err == nil {
		t.Fatal("invalid UTF-8 document was accepted")
	}
}
