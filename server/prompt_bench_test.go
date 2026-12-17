package server

import (
	"context"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/template"
)

func benchPromptModel(tb testing.TB) *Model {
	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		tb.Fatal(err)
	}
	return &Model{Template: tmpl}
}

func benchMsgs(n, chars int) []api.Message {
	var msgs []api.Message
	for i := 0; i < n; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, api.Message{Role: role, Content: strings.Repeat("w", chars)})
	}
	return msgs
}

func countingTokenizer(calls *int) tokenizeFunc {
	return func(_ context.Context, s string) ([]int, error) {
		*calls++
		return make([]int, len(s)/4), nil
	}
}

func opts4096() *api.Options {
	o := api.DefaultOptions()
	o.NumCtx = 4096
	return &o
}

func BenchmarkChatPromptTruncate(b *testing.B) {
	m := benchPromptModel(b)
	for _, c := range []struct {
		name string
		msgs []api.Message
	}{
		{"1msg", benchMsgs(1, 40)},
		{"2msg", benchMsgs(2, 40)},
		{"100msg_500tok", benchMsgs(100, 2000)},
		{"200msg_500tok", benchMsgs(200, 2000)},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			var tok int
			for b.Loop() {
				tok = 0
				if _, _, err := chatPrompt(b.Context(), m, countingTokenizer(&tok), opts4096(), c.msgs, nil, nil, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// One full render of all 100 messages, for reference.
func BenchmarkRenderPromptOnce100(b *testing.B) {
	m := benchPromptModel(b)
	msgs := benchMsgs(100, 2000)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := renderPrompt(m, msgs, nil, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTruncateNativeChatMessages(b *testing.B) {
	for _, c := range []struct {
		name string
		msgs []api.Message
	}{
		{"100msg_500tok", benchMsgs(100, 2000)},
		{"200msg_500tok", benchMsgs(200, 2000)},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			r := &equivNativeRunner{}
			for b.Loop() {
				if _, err := truncateNativeChatMessages(b.Context(), nil, r, opts4096(), llm.ChatRequest{Messages: c.msgs}, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
