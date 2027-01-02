package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwen3VLThinkingParserHonorsThinkValue(t *testing.T) {
	const answer = "The answer is 42."

	cases := []struct {
		name         string
		think        *api.ThinkValue
		wantContent  string
		wantThinking string
	}{
		{
			name:         "disabled",
			think:        &api.ThinkValue{Value: false},
			wantContent:  answer,
			wantThinking: "",
		},
		{
			name:         "enabled",
			think:        &api.ThinkValue{Value: true},
			wantContent:  "",
			wantThinking: answer,
		},
		{
			name:         "unset defaults to thinking",
			think:        nil,
			wantContent:  "",
			wantThinking: answer,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := &Qwen3VLParser{hasThinkingSupport: true}
			p.Init(nil, nil, tc.think)

			content, thinking, calls, err := p.Add(answer, true)
			if err != nil {
				t.Fatalf("Add: %v", err)
			}
			if len(calls) != 0 {
				t.Fatalf("calls = %v, want none", calls)
			}
			if content != tc.wantContent {
				t.Errorf("content = %q, want %q", content, tc.wantContent)
			}
			if thinking != tc.wantThinking {
				t.Errorf("thinking = %q, want %q", thinking, tc.wantThinking)
			}
		})
	}
}
