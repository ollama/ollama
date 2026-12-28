//go:build windows || darwin

package ui

import (
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
)

type replyHistory []store.Message

func (h *replyHistory) AppendMessage(_ string, msg store.Message) error {
	*h = append(*h, msg)
	return nil
}

func (h *replyHistory) UpdateLastMessage(id string, msg store.Message) error {
	return h.AppendMessage(id, msg)
}

func TestReplyCheckpointsAndInterruption(t *testing.T) {
	var saved replyHistory
	now := time.Unix(100, 0)
	chat := store.NewChat("test")
	reply := replyWriter{chat: chat, history: &saved, model: "example"}
	for i := range 1000 {
		fragment := "x"
		if err := reply.record(responses.ChatEvent{Content: &fragment}, now.Add(time.Duration(i)*time.Millisecond)); err != nil {
			t.Fatal(err)
		}
	}
	if len(saved) != 4 || len(saved[0].Content) != 1 || len(saved[3].Content) != 751 {
		t.Fatalf("unexpected checkpoints %d", len(saved))
	}
	if err := reply.flush(); err != nil {
		t.Fatal(err)
	}
	if err := reply.flush(); err != nil {
		t.Fatal(err)
	}
	if len(saved) != 5 || saved[4].Content != strings.Repeat("x", 1000) || len(chat.Messages) != 1 {
		t.Fatal("partial text was lost or saved twice")
	}
}

func TestReplyPersistsReasoningBeforeTool(t *testing.T) {
	var saved replyHistory
	now := time.Unix(120, 0)
	chat := store.NewChat("test")
	chat.Messages = append(chat.Messages, store.NewMessage("assistant", "", nil))
	reply := replyWriter{chat: chat, history: &saved, model: "example"}
	for _, chunk := range []responses.ChatEvent{
		{Thinking: ptr("check "), ThinkingTimeStart: &now},
		{Thinking: ptr("files")},
		{Content: ptr("Reading"), ThinkingTimeEnd: &now, ToolCalls: []store.ToolCall{{ID: "a"}}},
	} {
		if err := reply.record(chunk, now); err != nil {
			t.Fatal(err)
		}
	}
	if len(saved) != 2 || len(saved[1].ToolCalls) != 1 || saved[1].ToolCalls[0].ID != "a" || saved[1].Content != "Reading" || saved[1].Thinking != "check files" || saved[1].ThinkingTimeStart == nil || saved[1].ThinkingTimeEnd == nil {
		t.Fatal("incomplete tool call or reasoning checkpoint")
	}
	chat.Messages = append(chat.Messages, store.NewMessage("tool", "example", nil))
	if err := reply.record(responses.ChatEvent{Content: ptr("Done")}, now); err != nil {
		t.Fatal(err)
	}
	if saved[2].Thinking != "" || saved[2].Content != "Done" {
		t.Fatal("answer inherited a previous message")
	}
}
