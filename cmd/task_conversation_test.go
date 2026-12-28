package cmd

import (
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestTaskConversationSharesUnchangedHistory(t *testing.T) {
	turn := []api.Message{{Role: "user", Content: "question"}, {Role: "assistant", Content: "answer"}}
	var c taskConversation
	first := make([]api.Message, 0, 8)
	c.record(1, append(first, turn...))
	c.record(2, append(slices.Clone(c.prompt), turn...))
	c.record(3, append(slices.Clone(c.prompt), turn...))
	if &c.sent[1].prompt[0] != &c.prompt[0] || &c.sent[2].prompt[0] != &c.prompt[0] {
		t.Fatal("retained a new message array for an unchanged prefix")
	}
	// Replacing a middle turn must not overwrite a still-live history.
	next := c
	next.back(2)
	next.record(4, append(slices.Clone(next.prompt), api.Message{Role: "user", Content: "replacement"}))
	if len(c.prompt) != 6 || c.prompt[2].Content != "question" || c.sent[1].id != 2 {
		t.Fatalf("staged edit changed the original conversation: %+v", c)
	}
	if len(next.prompt) != 3 || next.prompt[2].Content != "replacement" || len(next.sent) != 2 || next.sent[1].id != 4 {
		t.Fatalf("wrong replacement: %+v", next)
	}
}

func TestTaskConversationRewindsAcrossRewrittenHistory(t *testing.T) {
	original := []api.Message{
		{Role: "user", Content: "describe", Images: []api.ImageData{{1, 2, 3}}},
		{Role: "assistant", Content: "picture"},
	}
	for _, tt := range []struct {
		name   string
		prefix []api.Message
	}{
		{"compaction", agent.CompactionSummaryMessages("Earlier work", false)},
		{"attachment", []api.Message{{Role: "user", Content: "describe", Images: []api.ImageData{{4, 5, 6}}}, original[1]}},
		{"shorter", nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var c taskConversation
			c.load(original)
			after := append(slices.Clone(tt.prefix), api.Message{Role: "user", Content: "next"})
			c.record(2, after)
			c.record(3, append(slices.Clone(after), api.Message{Role: "user", Content: "last"}))
			c.back(3)
			if !reflect.DeepEqual(c.prompt, after) {
				t.Fatalf("wrong rewritten history: %+v", c.prompt)
			}
			c.back(2)
			if !reflect.DeepEqual(c.prompt, original) {
				t.Fatalf("lost original history: %+v", c.prompt)
			}
		})
	}
}
