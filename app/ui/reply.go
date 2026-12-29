//go:build windows || darwin

package ui

import (
	"strings"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
)

type replyStore interface {
	AppendMessage(string, store.Message) error
	UpdateLastMessage(string, store.Message) error
}

// Send every chunk to the webview, but checkpoint text to SQLite at most
// four times a second between the first chunk, tool calls and stream end.
type replyWriter struct {
	history           replyStore
	chat              *store.Chat
	model             string
	content, thinking strings.Builder
	lastSave          time.Time
	pending           bool
}

func (r *replyWriter) record(chunk responses.ChatEvent, now time.Time) error {
	n := len(r.chat.Messages)
	fresh := n == 0 || r.chat.Messages[n-1].Role != "assistant"
	if fresh {
		r.chat.Messages = append(r.chat.Messages, store.NewMessage("assistant", "", &store.MessageOptions{Model: r.model}))
		r.content.Reset()
		r.thinking.Reset()
	}
	msg := &r.chat.Messages[len(r.chat.Messages)-1]
	if !fresh && r.lastSave.IsZero() {
		r.content.WriteString(msg.Content)
		r.thinking.WriteString(msg.Thinking)
	}
	if chunk.Content != nil {
		r.content.WriteString(*chunk.Content)
	}
	if chunk.Thinking != nil {
		r.thinking.WriteString(*chunk.Thinking)
	}
	msg.Content, msg.Thinking = r.content.String(), r.thinking.String()
	msg.UpdatedAt = now
	if chunk.ThinkingTimeStart != nil {
		msg.ThinkingTimeStart = chunk.ThinkingTimeStart
	}
	if chunk.ThinkingTimeEnd != nil {
		msg.ThinkingTimeEnd = chunk.ThinkingTimeEnd
	}
	if len(chunk.ToolCalls) != 0 {
		msg.ToolCalls = chunk.ToolCalls
	}
	if fresh {
		r.lastSave = now
		return r.history.AppendMessage(r.chat.ID, *msg)
	}
	r.pending = true
	if len(chunk.ToolCalls) > 0 || now.Sub(r.lastSave) >= 250*time.Millisecond {
		return r.flush()
	}
	return nil
}

func (r *replyWriter) flush() error {
	if !r.pending {
		return nil
	}
	msg := r.chat.Messages[len(r.chat.Messages)-1]
	r.lastSave, r.pending = msg.UpdatedAt, false
	return r.history.UpdateLastMessage(r.chat.ID, msg)
}
