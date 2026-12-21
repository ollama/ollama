package server

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/template"
)

const chatMLTemplate = `{% for message in messages %}{{'<|im_start|>' + message['role'] + '
' + message['content'] + '<|im_end|>' + '
'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant
' }}{% endif %}`

func truncationHistory(n int) []api.Message {
	msgs := make([]api.Message, n)
	for i := range msgs {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs[i] = api.Message{Role: role, Content: fmt.Sprintf("message%d", i)}
	}
	return msgs
}

func TestTruncateNativeChatMessages(t *testing.T) {
	m := &Model{metadata: ggufMetadata{KV: map[string]any{"tokenizer.chat_template": chatMLTemplate}}}
	calls := 0
	r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		calls++
		return strings.Repeat("word ", len(req.Messages)), nil
	}}
	opts := api.DefaultOptions()
	history := truncationHistory(129)
	for _, system := range [][]api.Message{nil, {{Role: "system", Content: "instructions"}}} {
		req := llm.ChatRequest{Messages: slices.Concat(system, history)}
		// One token per message. Exercise every possible cut, including a
		// final user message that cannot fit alongside the system message.
		for limit := 1; limit <= len(req.Messages)+1; limit++ {
			opts.NumCtx = limit
			calls = 0
			got, err := truncateNativeChatMessages(t.Context(), m, r, &opts, req, true)
			if err != nil {
				t.Fatal(err)
			}
			keep := min(len(history), max(1, limit-len(system)))
			want := slices.Concat(system, history[len(history)-keep:])
			if diff := cmp.Diff(want, got); diff != "" {
				t.Fatalf("limit %d (-want +got):\n%s", limit, diff)
			}
			maxCalls := 3 // Full prompt, exact estimate, and its neighbor.
			if limit >= len(req.Messages) {
				maxCalls = 1
			} else if limit == len(req.Messages)-1 {
				maxCalls = 2
			}
			if calls > maxCalls {
				t.Fatalf("limit %d took %d calls, want at most %d", limit, calls, maxCalls)
			}
		}
	}
}

func TestTruncateNativeChatMessagesFallback(t *testing.T) {
	// Even small changes to a known template can introduce a conditional
	// header. With 11 turns the first fit is at cut 3, but cut 8 is too long.
	r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		n := len(req.Messages)
		if req.Messages[0].Role == "user" {
			n += 12
		}
		return strings.Repeat("word ", n), nil
	}}
	opts := api.DefaultOptions()
	opts.NumCtx = 8
	for _, tc := range []struct {
		name    string
		jinja   string
		tools   api.Tools
		message api.Message
	}{
		{name: "edited template", jinja: chatMLTemplate + " "},
		{name: "tools", jinja: chatMLTemplate, tools: api.Tools{{Type: "function"}}},
		{name: "images", jinja: chatMLTemplate, message: api.Message{Role: "user", Images: []api.ImageData{{1}}}},
		{name: "reasoning", jinja: chatMLTemplate, message: api.Message{Role: "assistant", Thinking: "thinking"}},
		{name: "interleaved system", jinja: chatMLTemplate, message: api.Message{Role: "system", Content: "later system"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Model{metadata: ggufMetadata{KV: map[string]any{"tokenizer.chat_template": tc.jinja}}}
			req := llm.ChatRequest{Messages: truncationHistory(11), Tools: tc.tools}
			if tc.message.Role == "assistant" {
				req.Messages[7] = tc.message
			} else if tc.message.Role != "" {
				req.Messages[8] = tc.message
			}
			got, err := truncateNativeChatMessages(t.Context(), m, r, &opts, req, true)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(req.Messages[3:], got); diff != "" {
				t.Fatalf("non-monotone template (-want +got):\n%s", diff)
			}
		})
	}
}

func TestTruncateNativeChatMessagesKeepsSystemImages(t *testing.T) {
	m := &Model{ProjectorPaths: []string{"vision"}}
	r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		return strings.Repeat("word ", len(req.Messages)), nil
	}}
	msgs := []api.Message{
		{Role: "system", Content: "first"},
		{Role: "user", Content: "old"},
		{Role: "system", Content: "second", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "old answer"},
		{Role: "user", Content: "latest"},
	}
	opts := api.DefaultOptions()
	opts.NumCtx = 768 + 3
	got, err := truncateNativeChatMessages(t.Context(), m, r, &opts, llm.ChatRequest{Messages: msgs}, true)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]api.Message{msgs[0], msgs[2], msgs[4]}, got); diff != "" {
		t.Fatalf("system messages and final turn (-want +got):\n%s", diff)
	}
}

func TestChatPromptConditionalHeader(t *testing.T) {
	tmpl, err := template.Parse(`{{if eq (index .Messages 0).Role "user"}}` + strings.Repeat("header ", 12) + `{{end}}{{range .Messages}}{{.Content}} {{end}}`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Template: tmpl}
	msgs := truncationHistory(11)
	opts := api.DefaultOptions()
	opts.NumCtx = 8
	got, _, _, err := chatPrompt(t.Context(), m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	want, err := renderPrompt(m, msgs[3:], nil, nil)
	if err != nil || got != want {
		t.Fatalf("got %q, want %q (error %v)", got, want, err)
	}
}

func TestChatPromptRetainsMeasuredSuffix(t *testing.T) {
	named, err := template.Named(chatMLTemplate)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := template.Parse(string(named.Bytes))
	if err != nil {
		t.Fatal(err)
	}
	opts := api.DefaultOptions()
	system := []api.Message{{Role: "system", Content: "instructions"}}
	msgs := truncationHistory(33)
	// Skew the estimate in both directions as the cut moves past this turn.
	msgs[12].Content = strings.Repeat("long answer ", 100)
	calls := 0
	tokenize := func(_ context.Context, p string, _ []llm.PromptSegment) ([]int, error) {
		calls++
		return make([]int, len(p)), nil
	}
	for _, m := range []*Model{{Config: testConfigWithRenderer("qwen3.5")}, {Template: tmpl}} {
		for _, n := range []int{1, 3, len(msgs)} {
			for i := range n {
				want, err := renderPrompt(m, slices.Concat(system, msgs[i:n]), nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				opts.NumCtx = len(want)
				if i == n-1 {
					opts.NumCtx = 1 // Even the shortest prompt is too large.
				}
				calls = 0
				got, _, _, err := chatPrompt(t.Context(), m, tokenize, &opts, slices.Concat(system, msgs[:n]), nil, nil, true)
				if err != nil || got != want || calls > 8 {
					t.Fatalf("length %d, cut %d, calls %d, err %v: got %q, want %q", n, i, calls, err, got, want)
				}
			}
		}
	}
}

func BenchmarkChatPromptTruncation(b *testing.B) {
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	msgs := truncationHistory(129)
	tokenize := promptTokenizer(&mockRunner{})
	opts := api.DefaultOptions()
	for _, limit := range []int{4096, 64} {
		b.Run(fmt.Sprintf("ctx%d", limit), func(b *testing.B) {
			opts.NumCtx = limit
			b.ReportAllocs()
			for b.Loop() {
				if _, _, _, err := chatPrompt(b.Context(), m, tokenize, &opts, msgs, nil, nil, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
