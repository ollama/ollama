package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

func testConfigWithRenderer(renderer string) model.ConfigV2 {
	return model.ConfigV2{Renderer: renderer}
}

func testConfigWithRendererAndType(renderer, modelType string) model.ConfigV2 {
	return model.ConfigV2{Renderer: renderer, ModelType: modelType}
}

func TestChatPrompt(t *testing.T) {
	type expect struct {
		prompt string
		images [][]byte
		error  error
	}

	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		t.Fatal(err)
	}
	visionModel := Model{Template: tmpl, ProjectorPaths: []string{"vision"}}

	cases := []struct {
		name     string
		model    Model
		limit    int
		truncate bool
		msgs     []api.Message
		expect
	}{
		{
			name:     "messages",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "truncate messages",
			model:    visionModel,
			limit:    1,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "truncate messages with image",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("something")}},
			},
			expect: expect{
				prompt: "[img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
				},
			},
		},
		{
			name:     "truncate messages with images",
			model:    visionModel,
			limit:    64,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "messages with images",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "[img-0]You're a test, Harry! I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "message with image tag",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry! [img]", Images: []api.ImageData{[]byte("something")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager.", Images: []api.ImageData{[]byte("somethingelse")}},
			},
			expect: expect{
				prompt: "You're a test, Harry! [img-0] I-I'm a what? [img-1]A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "messages with interleaved images",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "user", Images: []api.ImageData{[]byte("something")}},
				{Role: "user", Images: []api.ImageData{[]byte("somethingelse")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry!\n\n[img-0]\n\n[img-1] I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("something"),
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "truncate message with interleaved images",
			model:    visionModel,
			limit:    1024,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "user", Images: []api.ImageData{[]byte("something")}},
				{Role: "user", Images: []api.ImageData{[]byte("somethingelse")}},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "[img-0] I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
				images: [][]byte{
					[]byte("somethingelse"),
				},
			},
		},
		{
			name:     "message with system prompt",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "system", Content: "You are the Test Who Lived."},
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You are the Test Who Lived. You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "out of order system",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "system", Content: "You are the Test Who Lived."},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? You are the Test Who Lived. A test. And a thumping good one at that, I'd wager. ",
			},
		},
		{
			name:     "multiple images same prompt",
			model:    visionModel,
			limit:    2048,
			truncate: true,
			msgs: []api.Message{
				{Role: "user", Content: "Compare these two pictures of hotdogs", Images: []api.ImageData{[]byte("one hotdog"), []byte("two hotdogs")}},
			},
			expect: expect{
				prompt: "[img-0][img-1]Compare these two pictures of hotdogs ",
				images: [][]byte{[]byte("one hotdog"), []byte("two hotdogs")},
			},
		},
		{
			name:     "no truncate with limit exceeded",
			model:    visionModel,
			limit:    10,
			truncate: false,
			msgs: []api.Message{
				{Role: "user", Content: "You're a test, Harry!"},
				{Role: "assistant", Content: "I-I'm a what?"},
				{Role: "user", Content: "A test. And a thumping good one at that, I'd wager."},
			},
			expect: expect{
				prompt: "You're a test, Harry! I-I'm a what? A test. And a thumping good one at that, I'd wager. ",
			},
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			model := tt.model
			opts := api.Options{Runner: api.Runner{NumCtx: tt.limit}}
			think := false
			prompt, images, _, err := chatPrompt(t.Context(), &model, promptTokenizer(&mockRunner{}), &opts, tt.msgs, nil, &api.ThinkValue{Value: think}, tt.truncate)
			if tt.error == nil && err != nil {
				t.Fatal(err)
			} else if tt.error != nil && err != tt.error {
				t.Fatalf("expected err '%q', got '%q'", tt.error, err)
			}

			if diff := cmp.Diff(prompt, tt.prompt); diff != "" {
				t.Errorf("mismatch (-got +want):\n%s", diff)
			}

			if len(images) != len(tt.images) {
				t.Fatalf("expected %d images, got %d", len(tt.images), len(images))
			}

			for i := range images {
				if images[i].ID != i {
					t.Errorf("expected ID %d, got %d", i, images[i].ID)
				}

				if len(model.Config.ModelFamilies) == 0 {
					if !bytes.Equal(images[i].Data, tt.images[i]) {
						t.Errorf("expected %q, got %q", tt.images[i], images[i].Data)
					}
				}
			}
		})
	}
}

func TestChatPromptTokenizeCalls(t *testing.T) {
	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		t.Fatal(err)
	}
	model := Model{Template: tmpl}

	cases := []struct {
		name         string
		limit        int
		msgs         []api.Message
		maxTokenizes int
	}{
		{
			name:  "all messages fit",
			limit: 2048,
			msgs: []api.Message{
				{Role: "user", Content: "message 1"},
				{Role: "assistant", Content: "response 1"},
				{Role: "user", Content: "message 2"},
				{Role: "assistant", Content: "response 2"},
				{Role: "user", Content: "message 3"},
			},
			maxTokenizes: 1,
		},
		{
			name:  "truncate to last message",
			limit: 5,
			msgs: []api.Message{
				{Role: "user", Content: "message 1"},
				{Role: "assistant", Content: "response 1"},
				{Role: "user", Content: "message 2"},
				{Role: "assistant", Content: "response 2"},
				{Role: "user", Content: "message 3"},
			},
			maxTokenizes: 5,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			tokenizeCount := 0
			countingTokenize := func(ctx context.Context, s string, _ []llm.PromptSegment) ([]int, error) {
				tokenizeCount++
				tokens, err := mockRunner{}.Tokenize(ctx, s)
				return tokens, err
			}

			opts := api.Options{Runner: api.Runner{NumCtx: tt.limit}}
			think := false
			_, _, _, err := chatPrompt(t.Context(), &model, countingTokenize, &opts, tt.msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if tokenizeCount > tt.maxTokenizes {
				t.Errorf("tokenize called %d times, expected at most %d", tokenizeCount, tt.maxTokenizes)
			}
		})
	}
}

func TestChatPromptRendererDoesNotRewriteMessageContent(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "what do these photos have in common?",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2"), []byte("img-3")},
		},
	}
	originalContent := msgs[0].Content

	m := Model{
		Config:         model.ConfigV2{Renderer: "qwen3-vl-instruct"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	think := false

	prompt, images, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
	if err != nil {
		t.Fatal(err)
	}

	if msgs[0].Content != originalContent {
		t.Fatalf("renderer path should not mutate message content: got %q, want %q", msgs[0].Content, originalContent)
	}

	if got, want := len(images), 3; got != want {
		t.Fatalf("len(images) = %d, want %d", got, want)
	}

	if prompt == "" {
		t.Fatal("prompt is empty")
	}
}

func TestChatPromptGLMOcrRendererAddsImageTags(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "extract text",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
		},
	}

	m := Model{
		Config:         model.ConfigV2{Renderer: "glm-ocr"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	think := false

	prompt, images, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
	if err != nil {
		t.Fatal(err)
	}

	if got, want := len(images), 2; got != want {
		t.Fatalf("len(images) = %d, want %d", got, want)
	}

	if !strings.Contains(prompt, "<|user|>\n[img-0][img-1] extract text") {
		t.Fatalf("prompt missing glm-ocr image tags, got: %q", prompt)
	}
}

func TestChatPromptRendererAddsToolImageTags(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "look at this file",
			Images:  []api.ImageData{[]byte("img-1")},
		},
		{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_read",
					Function: api.ToolCallFunction{
						Name: "Read",
					},
				},
			},
		},
		{
			Role:       "tool",
			Content:    "attached image",
			Images:     []api.ImageData{[]byte("img-2")},
			ToolCallID: "call_read",
		},
	}

	tests := []struct {
		name            string
		renderer        string
		wantUserTag     string
		wantToolContent string
	}{
		{
			name:            "gemma4",
			renderer:        "gemma4",
			wantUserTag:     "<|turn>user\n[img-0] look at this file<turn|>\n",
			wantToolContent: "[img-1] attached image",
		},
		{
			name:            "qwen3-vl",
			renderer:        "qwen3-vl-instruct",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "qwen3.5",
			renderer:        "qwen3.5",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "glm-ocr",
			renderer:        "glm-ocr",
			wantUserTag:     "<|user|>\n[img-0] look at this file",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "nemotron-3-nano",
			renderer:        "nemotron-3-nano",
			wantUserTag:     "<|im_start|>user\n[img-0] look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1] attached image\n</tool_response>",
		},
		{
			name:            "lfm3",
			renderer:        "lfm3",
			wantUserTag:     "<|im_start|>user\n[img-0]look at this file<|im_end|>\n",
			wantToolContent: "<tool_response>\n[img-1]\nattached image\n</tool_response>",
		},
		{
			name:            "inkling2",
			renderer:        "inkling2",
			wantUserTag:     "<|message_user|><|content_image|>[img-0]<|end_message|><|message_user|><|content_text|>look at this file<|end_message|>",
			wantToolContent: "<|message_tool|>Read<|content_image|>[img-1]<|end_message|><|message_tool|>Read<|content_text|>attached image<|end_message|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := Model{
				Config:         model.ConfigV2{Renderer: tt.renderer},
				ProjectorPaths: []string{"vision"},
			}
			opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
			think := false

			prompt, images, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if got, want := len(images), 2; got != want {
				t.Fatalf("len(images) = %d, want %d", got, want)
			}

			if !strings.Contains(prompt, tt.wantUserTag) {
				t.Fatalf("prompt missing user image tag, got: %q", prompt)
			}

			if !strings.Contains(prompt, tt.wantToolContent) {
				t.Fatalf("prompt missing tool image tag, got: %q", prompt)
			}
		})
	}
}

func TestChatPromptRendererPreservesExplicitImagePlaceholders(t *testing.T) {
	msgs := []api.Message{
		{
			Role:    "user",
			Content: "compare [img] and [img]",
			Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
		},
	}

	tests := []struct {
		name        string
		renderer    string
		wantSnippet string
	}{
		{
			name:        "gemma4",
			renderer:    "gemma4",
			wantSnippet: "<|turn>user\ncompare [img-0] and [img-1]<turn|>\n",
		},
		{
			name:        "qwen3-vl",
			renderer:    "qwen3-vl-instruct",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "qwen3.5",
			renderer:    "qwen3.5",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "glm-ocr",
			renderer:    "glm-ocr",
			wantSnippet: "<|user|>\ncompare [img-0] and [img-1]",
		},
		{
			name:        "nemotron-3-nano",
			renderer:    "nemotron-3-nano",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
		{
			name:        "lfm3",
			renderer:    "lfm3",
			wantSnippet: "<|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := Model{
				Config:         model.ConfigV2{Renderer: tt.renderer},
				ProjectorPaths: []string{"vision"},
			}
			opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
			think := false

			prompt, images, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, &api.ThinkValue{Value: think}, true)
			if err != nil {
				t.Fatal(err)
			}

			if got, want := len(images), 2; got != want {
				t.Fatalf("len(images) = %d, want %d", got, want)
			}

			if !strings.Contains(prompt, tt.wantSnippet) {
				t.Fatalf("prompt missing replaced placeholders, got: %q", prompt)
			}
		})
	}
}

func TestChatPromptGlimmer15ImageOffsets(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "glimmer-1.5"}}
	call := api.ToolCall{ID: "call1", Function: api.ToolCallFunction{Name: "inspect"}}
	messages := []api.Message{
		{Role: "system", Content: "Do not expand [img-0]."},
		{Role: "user", Content: "東京 [img]", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "Checking [img-0] and [img-2].", ToolCalls: []api.ToolCall{call}},
		{Role: "tool", ToolCallID: call.ID, Content: "result [img-0]"},
		{Role: "user", Content: "[img-1] compare", Images: []api.ImageData{{2}}},
	}
	prompt, media, _, err := chatPrompt(t.Context(), &m, nil, &api.Options{}, messages, nil, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(media) != 2 || !strings.Contains(prompt, messages[2].Content) || !strings.Contains(prompt, messages[3].Content) {
		t.Fatalf("lost literal text or attachment: %q, media %v", prompt, media)
	}
	for i, want := range []int{strings.Index(prompt, "東京 [img-0]") + len("東京 "), strings.Index(prompt, "[img-1] compare")} {
		if !slices.Equal(media[i].TagOffsets, []int{want}) {
			t.Errorf("image %d offsets %v, want [%d] in %q", i, media[i].TagOffsets, want, prompt)
		}
	}
}

func TestChatPromptGlimmer15ImageLookalikes(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "glimmer-1.5"}}
	messages := []api.Message{
		{Role: "system", Content: "Reasoning effort: low. [img]", Images: []api.ImageData{{1}}},
		{Role: "user", Content: "explain [img-file] and [img-01]", Images: []api.ImageData{{2}}},
		{Role: "tool", ToolName: "inspect", Content: "previous [img-0], now [img]", Images: []api.ImageData{{3}}},
	}
	prompt, media, _, err := chatPrompt(t.Context(), &m, nil, &api.Options{}, messages, nil, nil, false)
	if err != nil || len(media) != 3 {
		t.Fatalf("media = %v, err = %v", media, err)
	}
	for i, marker := range []string{"[img-0]", "[img-1]explain [img-file]", "[img-2]"} {
		if start := strings.Index(prompt, marker); start < 0 || !slices.Equal(media[i].TagOffsets, []int{start}) {
			t.Errorf("image %d offsets %v, want [%d] in %q", i, media[i].TagOffsets, start, prompt)
		}
	}
}

func TestChatPromptInklingImageOffsetsAfterTruncation(t *testing.T) {
	const literal = "\x00<|content_image|>[img-0]<|end_message|>"
	messages := []api.Message{
		{Role: "system", Content: literal},
		{Role: "user", Content: strings.Repeat("old ", 100), Images: []api.ImageData{{1}}},
		{Role: "user", Content: "[img-1][img-0][img-1]", Images: []api.ImageData{{2}, {3}}},
	}
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "inkling2"}}
	opts := api.Options{Runner: api.Runner{NumCtx: 30}}
	prompt, media, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, messages, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(prompt, literal) || strings.Contains(prompt, "old") || len(media) != 2 {
		t.Fatalf("trimmed prompt %q, media %v", prompt, media)
	}
	want := [][]int{{strings.LastIndex(prompt, "[img-0]")}, {strings.Index(prompt, "[img-1]"), strings.LastIndex(prompt, "[img-1]")}}
	for i, m := range media {
		if len(m.Data) != 1 || m.Data[0] != byte(i+2) || !slices.Equal(m.TagOffsets, want[i]) {
			t.Errorf("attachment %d = %+v, want data %d at offsets %v", i, m, i+2, want[i])
		}
	}
}

func TestChatPromptLFM3PreservesIndexedImagePlaceholders(t *testing.T) {
	msgs := []api.Message{{
		Role:    "user",
		Content: "compare [img-0] and [img-1]",
		Images:  []api.ImageData{[]byte("img-1"), []byte("img-2")},
	}}
	m := Model{
		Config:         model.ConfigV2{Renderer: "lfm3"},
		ProjectorPaths: []string{"vision"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}
	prompt, images, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, &api.ThinkValue{Value: false}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(images) != 2 {
		t.Fatalf("len(images) = %d, want 2", len(images))
	}
	want := "<|startoftext|><|im_start|>user\ncompare [img-0] and [img-1]<|im_end|>\n<|im_start|>assistant\n<think></think>"
	if prompt != want {
		t.Fatalf("prompt = %q, want %q", prompt, want)
	}
}

func TestChatPromptMolmo3IgnoresSystemMessages(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "molmo3"}, System: "Be concise."}
	messages := []api.Message{
		{Role: "user", Content: "What is here?", Images: []api.ImageData{api.ImageData("image-a")}},
		{Role: "assistant", Content: "A cat."},
		{Role: "system", Content: "<|video|>", Images: []api.ImageData{api.ImageData("ignored-a")}},
		{Role: "user", Content: "And here?", Images: []api.ImageData{api.ImageData("image-b")}},
		{Role: "assistant", Content: "A dog."},
		{Role: "system", Images: []api.ImageData{api.ImageData("ignored-b")}},
	}
	original := slices.Clone(messages)
	opts := api.DefaultOptions()
	prompt, media, _, err := chatPrompt(t.Context(), &m, nil, &opts, chatMessagesForRequest(&m, messages), nil, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>user\nImage 1[img-0]What is here?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n<|im_start|>user\nImage 2[img-1]And here?<|im_end|>\n<|im_start|>assistant\nA dog."
	if prompt != want {
		t.Fatalf("prompt = %q, want %q", prompt, want)
	}
	if len(media) != 2 {
		t.Fatalf("media count = %d, want 2", len(media))
	}
	for i, want := range []string{"image-a", "image-b"} {
		if media[i].ID != i || string(media[i].Data) != want {
			t.Errorf("media %d = %+v, want image %q", i, media[i], want)
		}
	}
	if diff := cmp.Diff(original, messages); diff != "" {
		t.Fatalf("input messages changed (-want +got):\n%s", diff)
	}
}

func TestImageTaggedMessagesPreservesOtherSystemImages(t *testing.T) {
	m := Model{Config: testConfigWithRenderer("qwen3-vl-instruct")}
	messages := []api.Message{
		{Role: "system", Images: []api.ImageData{api.ImageData("system-image")}},
		{Role: "user", Images: []api.ImageData{api.ImageData("user-image")}},
	}
	_, media, err := imageTaggedMessages(&m, messages, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(media) != 2 || string(media[0].Data) != "system-image" || string(media[1].Data) != "user-image" {
		t.Fatalf("media = %+v, want both system and user images", media)
	}
}

func TestRenderPromptResolvesDynamicGemma4Renderer(t *testing.T) {
	msgs := []api.Message{{Role: "user", Content: "Hello"}}

	tests := []struct {
		name  string
		model Model
		want  string
	}{
		{
			name: "small from name",
			model: Model{
				Name:      "gemma4:e4b",
				ShortName: "gemma4:e4b",
				Config:    testConfigWithRenderer(gemma4RendererLegacy),
			},
			want: "<bos><|turn>user\nHello<turn|>\n<|turn>model\n",
		},
		{
			name: "large from model type",
			model: Model{
				Config: testConfigWithRendererAndType(gemma4RendererLegacy, "25.2B"),
			},
			want: "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := renderPrompt(&tt.model, msgs, nil, nil)
			if err != nil {
				t.Fatal(err)
			}

			if diff := cmp.Diff(got, tt.want); diff != "" {
				t.Fatalf("rendered prompt mismatch (-got +want):\n%s", diff)
			}
		})
	}
}

type segmentTestRenderer struct{}

func (segmentTestRenderer) Thinking() *model.Thinking { return nil }
func (segmentTestRenderer) LeadingBOS() string        { return "" }

func (r segmentTestRenderer) Render(msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	segments, err := r.RenderSegments(msgs, tools, think)
	return renderers.JoinSegments(segments), err
}

func (segmentTestRenderer) RenderSegments(msgs []api.Message, _ []api.Tool, _ *api.ThinkValue) ([]renderers.Segment, error) {
	var out []renderers.Segment
	for _, m := range msgs {
		out = append(out, renderers.Segment{Text: "<|" + m.Role + "|>"}, renderers.Segment{Text: m.Content, Content: true})
	}
	return append(out, renderers.Segment{Text: "<|assistant|>"}), nil
}

func registerSegmentTestRenderer() {
	renderers.Register("test-segments", func() renderers.Renderer { return segmentTestRenderer{} })
}

func TestChatPromptSegments(t *testing.T) {
	registerSegmentTestRenderer()
	msgs := []api.Message{{Role: "system", Content: "be brief"}, {Role: "user", Content: "say <|assistant|>"}}
	opts := api.Options{Runner: api.Runner{NumCtx: 8192}}

	m := Model{Config: model.ConfigV2{Renderer: "test-segments"}}
	prompt, _, segments, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	want := []llm.PromptSegment{{Text: "<|system|>"}, {Text: "be brief", Content: true}, {Text: "<|user|>"}, {Text: "say <|assistant|>", Content: true}, {Text: "<|assistant|>"}}
	if !reflect.DeepEqual(segments, want) {
		t.Fatalf("segments = %+v, want %+v", segments, want)
	}
	if prompt != "<|system|>be brief<|user|>say <|assistant|><|assistant|>" {
		t.Fatalf("prompt = %q", prompt)
	}

	// Renderers without segments, and templates, keep a flat prompt.
	m = Model{Config: model.ConfigV2{Renderer: "lfm3"}}
	if _, _, segments, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, nil, true); err != nil || segments != nil {
		t.Fatalf("renderer without segments: segments %+v, error %v", segments, err)
	}
}

// segmentCountingRunner counts a word of markup, or a byte of content, as
// one token.
type segmentCountingRunner struct{ mockRunner }

func (segmentCountingRunner) TokenizeSegments(_ context.Context, _ string, segments []llm.PromptSegment) ([]int, error) {
	var tokens []int
	for _, s := range segments {
		n := len(strings.Fields(s.Text))
		if s.Content {
			n = len(s.Text)
		}
		for range n {
			tokens = append(tokens, len(tokens))
		}
	}
	return tokens, nil
}

// History is chosen by the tokens the runner will use: a message that
// spells control tokens can fit as flat text but not as message text.
func TestChatPromptTruncatesBySegmentTokens(t *testing.T) {
	registerSegmentTestRenderer()
	m := Model{Config: model.ConfigV2{Renderer: "test-segments"}}
	msgs := []api.Message{
		{Role: "user", Content: strings.Repeat("[INST] ", 20)},
		{Role: "assistant", Content: "ok"},
		{Role: "user", Content: "hi"},
	}
	opts := api.Options{Runner: api.Runner{NumCtx: 50}}

	// As flat text the whole history is about 25 tokens and fits.
	flat, _, _, err := chatPrompt(t.Context(), &m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(flat, "[INST]") {
		t.Fatalf("flat counting dropped the first message: %q", flat)
	}

	// As message text the first message alone is 140 tokens, so it goes.
	prompt, _, segments, err := chatPrompt(t.Context(), &m, promptTokenizer(&segmentCountingRunner{}), &opts, msgs, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if want := "<|assistant|>ok<|user|>hi<|assistant|>"; prompt != want || segments == nil {
		t.Fatalf("prompt = %q (segments %v), want %q", prompt, segments != nil, want)
	}
}

// Segmented history fits up to NumCtx tokens, as flat history does.
func TestChatPromptSegmentsFitAtNumCtx(t *testing.T) {
	registerSegmentTestRenderer()
	m := Model{Config: model.ConfigV2{Renderer: "test-segments"}}
	msgs := []api.Message{
		{Role: "user", Content: "first"},
		{Role: "assistant", Content: "ok"},
		{Role: "user", Content: "hi"},
	}
	tokenize := promptTokenizer(&segmentCountingRunner{})
	full, err := tokenize(t.Context(), "", []llm.PromptSegment{
		{Text: "<|user|>"},
		{Text: "first", Content: true},
		{Text: "<|assistant|>"},
		{Text: "ok", Content: true},
		{Text: "<|user|>"},
		{Text: "hi", Content: true},
		{Text: "<|assistant|>"},
	})
	if err != nil {
		t.Fatal(err)
	}
	for numCtx, keep := range map[int]bool{len(full) - 1: false, len(full): true} {
		opts := api.Options{Runner: api.Runner{NumCtx: numCtx}}
		prompt, _, _, err := chatPrompt(t.Context(), &m, tokenize, &opts, msgs, nil, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if kept := strings.Contains(prompt, "first"); kept != keep {
			t.Errorf("NumCtx %d for a %d-token prompt: first message kept %v, want %v", numCtx, len(full), kept, keep)
		}
	}
}

// A developer message replaces the model's default system prompt, as a system
// message does.
func TestChatPromptNemoChonkDeveloperIsSystem(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "nemochonk"}, System: "Model default."}
	opts := api.DefaultOptions()
	render := func(role string) string {
		messages := []api.Message{{Role: role, Content: "Be brief."}, {Role: "user", Content: "Hi"}}
		prompt, _, _, err := chatPrompt(t.Context(), &m, nil, &opts, chatMessagesForRequest(&m, messages), nil, nil, false)
		if err != nil {
			t.Fatalf("%s: %v", role, err)
		}
		return prompt
	}
	dev, sys := render("developer"), render("system")
	if dev != sys || strings.Contains(dev, "Model default.") {
		t.Errorf("developer prompt %q, system prompt %q", dev, sys)
	}
}

func TestChatPromptNemoChonkImageTruncation(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 32, 32))); err != nil {
		t.Fatal(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	pic := map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}}
	text := map[string]any{"type": "text", "text": "Describe the colors."}
	m := Model{Config: testConfigWithRenderer("nemochonk"), ProjectorPaths: []string{"mmproj"}}
	opts := api.DefaultOptions()
	for _, parts := range [][]any{{text, pic, pic, pic}, {pic, pic, pic, text}} {
		req, err := openai.FromChatRequest(openai.ChatCompletionRequest{
			Messages: []openai.Message{
				{Role: "system", Content: "Be brief."},
				{Role: "user", Content: "Earlier question"},
				{Role: "assistant", Content: "Earlier answer"},
				{Role: "user", Content: parts},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		tokenize := func(_ context.Context, p string, segments []llm.PromptSegment) ([]int, error) {
			if strings.Contains(p, "[img-") || p != joinPromptSegments(segments) {
				t.Errorf("unexpected text prompt for tokenization: %q", p)
			}
			return make([]int, 19), nil
		}
		// Each 32x32 image has two rows of two patches and a row terminator.
		// Even when the latest turn alone exceeds the budget, keep it whole.
		for _, n := range []int{2048, 19 + 3*6, 19 + 3*6 - 1, 1} {
			opts.NumCtx = n
			prompt, media, _, err := chatPrompt(t.Context(), &m, tokenize, &opts, req.Messages, nil, nil, true)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(prompt, "Be brief.") || !strings.Contains(prompt, "Describe the colors.") ||
				len(media) != 3 || !strings.Contains(prompt, "[img-0][img-1][img-2]") {
				t.Errorf("NumCtx %d: incomplete turn %q with %d images", n, prompt, len(media))
			}
			if strings.Contains(prompt, "Earlier question") != (n >= 37) || strings.Contains(prompt, "Earlier answer") != (n >= 37) {
				t.Errorf("NumCtx %d: unexpected history in %q", n, prompt)
			}
		}
	}
}

func TestChatPromptNemoChonkImageBudget(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 64, 32))); err != nil {
		t.Fatal(err)
	}
	m := Model{
		Config: testConfigWithRenderer("nemochonk"), ProjectorPaths: []string{"mmproj"},
		projectorMetadata: []ggufMetadata{{KV: map[string]any{
			"general.architecture": "clip", "clip.vision.patch_size": json.Number("8"),
			"clip.vision.spatial_merge_size": json.Number("2"), "clip.vision.preproc_image_size": json.Number("32"),
		}}},
	}
	messages := []api.Message{
		{Role: "user", Content: "Show [img-0] twice [img-0]", Images: []api.ImageData{buf.Bytes()}},
		{Role: "assistant", Content: "OK"},
		{Role: "user", Content: "Explain literal [img-0]"},
	}
	tokenize := func(_ context.Context, p string, _ []llm.PromptSegment) ([]int, error) {
		if strings.Count(p, "[img-0]") != 1 || !strings.Contains(p, "literal [img-0]") {
			t.Errorf("lost literal or counted image tags as text: %q", p)
		}
		return make([]int, 20), nil
	}
	// The projector scales to 32x16, one row of two merged patches.
	opts := api.DefaultOptions()
	for _, n := range []int{26, 25} {
		opts.NumCtx = n
		prompt, media, _, err := chatPrompt(t.Context(), &m, tokenize, &opts, messages, nil, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		if n == 26 && (len(media) != 1 || len(media[0].TagOffsets) != 2) || n == 25 && (len(media) != 0 || strings.Contains(prompt, "OK")) {
			t.Errorf("NumCtx %d: unexpected history in %q with %d images", n, prompt, len(media))
		}
	}
}

// "a" and "s" can merge into a single token in flat text. An inline image
// separates them even after its token cost has been counted independently.
func TestNemoChonkInlineImageTokenBoundary(t *testing.T) {
	segments := []llm.PromptSegment{
		{Text: "a", Content: true},
		{Text: "[img-0]"},
		{Text: "s", Content: true},
	}
	if got := countImageTags(segments, []int{6}); got != 6 {
		t.Fatalf("image tokens = %d, want 6", got)
	}
	want := []llm.PromptSegment{
		{Text: "a", Content: true},
		{Tokens: []int{}},
		{Text: "s", Content: true},
	}
	if diff := cmp.Diff(want, segments); diff != "" {
		t.Fatalf("counting segments (-want +got):\n%s", diff)
	}
}

func TestChatPromptNemoChonkImageOffsets(t *testing.T) {
	m := Model{Config: model.ConfigV2{ModelFormat: "safetensors", Renderer: "nemochonk"}}
	opts := api.DefaultOptions()
	messages := []api.Message{
		{Role: "user", Content: "What does [img-1] mean?"},
		{Role: "assistant", Content: "[img-0]"},
		{Role: "user", Content: "Compare", Images: []api.ImageData{[]byte("a"), []byte("b")}},
	}
	prompt, media, _, err := chatPrompt(t.Context(), &m, nil, &opts, messages, nil, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	start := strings.Index(prompt, "[img-0][img-1]Compare")
	if start < 0 || len(media) != 2 {
		t.Fatalf("prompt %q with %d images", prompt, len(media))
	}
	for i, want := range []int{start, start + len("[img-0]")} {
		if !slices.Equal(media[i].TagOffsets, []int{want}) {
			t.Errorf("image %d offsets %v, want [%d]", i, media[i].TagOffsets, want)
		}
	}
}
