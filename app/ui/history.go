//go:build windows || darwin

package ui

import (
	"cmp"
	"encoding/json"
	"log/slog"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/store"
)

// History keeps chats in the app's database, in the tables the Ollama app
// has always kept them in, so chats from before carry on here. Each block
// is a message:
//
//   - user: a user message
//   - text and thinking: an assistant message's content or thinking
//   - tool: an assistant message with one tool call, whose result holds the
//     call's state, output and patch
//   - error and end: messages with those roles
//
// Chats from before have assistant messages with tool calls, followed by
// tool messages with what each call returned.
type history struct {
	store *store.Store
	chats *chats

	mu      sync.Mutex
	pending map[string]bool
	timer   *time.Timer
}

// saveDelay gathers a reply's many small changes into one save.
const saveDelay = 500 * time.Millisecond

func newHistory(st *store.Store) *history {
	return &history{store: st, pending: make(map[string]bool)}
}

// changed says a chat's transcript changed. It's saved soon after.
func (h *history) changed(id string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.pending[id] = true
	if h.timer == nil {
		h.timer = time.AfterFunc(saveDelay, h.flush)
	}
}

// flush saves every chat that changed.
func (h *history) flush() {
	h.mu.Lock()
	ids := h.pending
	h.pending, h.timer = make(map[string]bool), nil
	h.mu.Unlock()
	for id := range ids {
		c, blocks, ok := h.chats.kept(id)
		if !ok {
			continue
		}
		if err := h.store.SetChat(toChat(c, blocks)); err != nil {
			slog.Warn("couldn't save a chat", "chat", id, "error", err)
		}
	}
}

// list returns the chats kept, as the lists show them.
func (h *history) list() []Summary {
	kept, err := h.store.Chats()
	if err != nil {
		slog.Warn("couldn't list the chats", "error", err)
		return nil
	}
	list := make([]Summary, 0, len(kept))
	for _, c := range kept {
		s := Summary{ID: c.ID, Title: c.Title, Started: c.CreatedAt, Updated: c.CreatedAt}
		if len(c.Messages) > 0 {
			if s.Title == "" {
				s.Title = firstLine(c.Messages[0].Content)
			}
			if !c.Messages[0].UpdatedAt.IsZero() {
				s.Updated = c.Messages[0].UpdatedAt
			}
		}
		if s.Title == "" {
			s.Title = "New chat"
		}
		list = append(list, s)
	}
	return list
}

// read returns a kept chat, its blocks, and what the model sees of it.
func (h *history) read(id string) (chat, []Block, []api.Message, error) {
	c, err := h.store.ChatWithOptions(id, true)
	if err != nil {
		return chat{}, nil, nil, err
	}
	info := chat{ID: c.ID, Title: c.Title, Created: c.CreatedAt, Updated: c.CreatedAt}
	for _, m := range c.Messages {
		if m.Model != "" {
			info.Model = m.Model
		}
		if m.UpdatedAt.After(info.Updated) {
			info.Updated = m.UpdatedAt
		}
	}
	return info, toBlocks(c.Messages), earlier(c.Messages), nil
}

// remove deletes a kept chat.
func (h *history) remove(id string) error {
	h.mu.Lock()
	delete(h.pending, id)
	h.mu.Unlock()
	return h.store.DeleteChat(id)
}

// toolResult is what a tool block keeps of its call.
type toolResult struct {
	State  string `json:"state,omitempty"`
	Output string `json:"output,omitempty"`
	Patch  string `json:"patch,omitempty"`
}

func raw(v any) *json.RawMessage {
	data, _ := json.Marshal(v)
	r := json.RawMessage(data)
	return &r
}

// toChat is what the database keeps of a chat.
func toChat(c chat, blocks []Block) store.Chat {
	chat := store.Chat{ID: c.ID, Title: c.Title, CreatedAt: c.Created}
	if chat.Title == "" {
		chat.Title = title(c)
	}
	for _, b := range blocks {
		at := time.UnixMilli(b.Time)
		m := store.Message{Role: b.Kind, Content: b.Text, Model: b.Model, CreatedAt: at, UpdatedAt: at}
		switch b.Kind {
		case "user":
			// A file is kept by its path, with an image's small copy, or
			// else by its name, with the file itself.
			for _, f := range b.Files {
				data := f.data
				if len(data) == 0 {
					data = thumbData(f.Thumb)
				}
				m.Attachments = append(m.Attachments, store.File{Filename: cmp.Or(f.Path, f.Name), Data: data})
			}
		case "text":
			m.Role = "assistant"
		case "thinking":
			m.Role, m.Content, m.Thinking = "assistant", "", b.Text
		case "tool":
			args, _ := json.Marshal(b.Args)
			m.Role = "assistant"
			m.ToolCalls = []store.ToolCall{{Type: "function", Function: store.ToolFunction{
				Name: b.Name, Arguments: string(args), Result: raw(toolResult{State: b.State, Output: b.Output, Patch: b.Patch}),
			}}}
		case "error":
			if b.Problem != nil {
				m.ToolResult = raw(b.Problem)
			}
		}
		chat.Messages = append(chat.Messages, m)
	}
	return chat
}

// toBlocks turns a chat's messages back into blocks: the ones this app
// keeps, and the ones the Ollama app kept before it, whose turns get the
// end block it didn't keep.
func toBlocks(messages []store.Message) []Block {
	var blocks []Block
	add := func(b Block, at time.Time) {
		if !at.IsZero() {
			b.Time = at.UnixMilli()
		}
		blocks = append(blocks, b)
	}
	var model string
	var replied time.Time
	end := func() {
		if n := len(blocks); n > 0 && blocks[n-1].Kind != "user" && blocks[n-1].Kind != "end" {
			add(Block{Kind: "end", Model: model, Local: model != "" && !catalog.IsCloud(model)}, replied)
		}
	}
	for _, m := range messages {
		at := m.CreatedAt
		if m.Role != "user" {
			model, replied = cmp.Or(m.Model, model), at
			if m.UpdatedAt.After(at) {
				replied = m.UpdatedAt
			}
		}
		switch m.Role {
		case "user":
			end()
			b := Block{Kind: "user", Text: m.Content}
			for _, f := range m.Attachments {
				a := Attached{Name: filepath.Base(f.Filename), Thumb: keptThumb(f.Data)}
				if filepath.IsAbs(f.Filename) {
					a.Path = f.Filename
				} else {
					a.data = f.Data
				}
				b.Files = append(b.Files, a)
			}
			add(b, at)
		case "assistant":
			if m.Thinking != "" {
				add(Block{Kind: "thinking", Text: m.Thinking, Model: m.Model}, at)
			}
			if m.Content != "" {
				add(Block{Kind: "text", Text: m.Content, Model: m.Model}, at)
			}
			for _, call := range m.ToolCalls {
				b := Block{Kind: "tool", Name: call.Function.Name, State: "done"}
				json.Unmarshal([]byte(call.Function.Arguments), &b.Args)
				if raw, ok := call.Function.Result.(*json.RawMessage); ok && raw != nil {
					var r toolResult
					if json.Unmarshal(*raw, &r) == nil && r.State != "" {
						b.State, b.Output, b.Patch = r.State, r.Output, r.Patch
					} else {
						b.Output = clip(string(*raw))
					}
				}
				add(b, at)
			}
		case "tool":
			// What a call from before returned goes with the call.
			output := m.Content
			if output == "" && m.ToolResult != nil {
				output = string(*m.ToolResult)
			}
			for i := len(blocks) - 1; i >= 0; i-- {
				if b := &blocks[i]; b.Kind == "tool" && b.Output == "" && (m.ToolName == "" || b.Name == m.ToolName) {
					b.Output = clip(output)
					break
				}
			}
		case "error":
			b := Block{Kind: "error", Text: m.Content}
			if m.ToolResult != nil {
				var p Problem
				if json.Unmarshal(*m.ToolResult, &p) == nil && p.Kind != "" {
					b.Problem = &p
				}
			}
			add(b, at)
		case "end":
			add(Block{Kind: "end", Model: m.Model, Local: m.Model != "" && !catalog.IsCloud(m.Model)}, at)
		}
	}
	end()
	return blocks
}

// earlier is what the model sees of a kept chat that carries on: what the
// person said, with their files as a message sends them, and the replies. A
// file kept by its path is read again, or if it's gone, its image's small
// copy is what's left.
func earlier(kept []store.Message) []api.Message {
	var messages []api.Message
	for _, m := range kept {
		switch {
		case m.Role == "user":
			msg := api.Message{Role: "user", Content: m.Content}
			var paths []string
			for _, f := range m.Attachments {
				name, data := filepath.Base(f.Filename), f.Data
				if filepath.IsAbs(f.Filename) {
					paths = append(paths, f.Filename)
					if d, ok := readFile(f.Filename); ok {
						data = d
					}
				}
				if isImage(data) {
					msg.Images = append(msg.Images, data)
				} else if text, ok := textOf(name, data); ok {
					msg.Content += inline(name, text)
				} else if !filepath.IsAbs(f.Filename) {
					msg.Content += "\n[The user attached " + name + ", which can't be read.]"
				}
			}
			msg.Content = strings.TrimSpace(msg.Content + attachedNote(paths))
			messages = append(messages, msg)
		case m.Role == "assistant" && m.Content != "":
			if n := len(messages); n > 0 && messages[n-1].Role == "assistant" {
				messages[n-1].Content += "\n\n" + m.Content
			} else {
				messages = append(messages, api.Message{Role: "assistant", Content: m.Content})
			}
		}
	}
	return messages
}
