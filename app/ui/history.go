//go:build windows || darwin

package ui

import (
	"cmp"
	"encoding/json"
	"fmt"
	"log/slog"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/agent"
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
//   - error, notice and end: messages with those roles
//
// Chats from before have assistant messages with tool calls, followed by
// tool messages with what each call returned.
type history struct {
	store *store.Store
	chats *chats

	mu      sync.Mutex
	pending map[string]bool
	timer   *time.Timer
	// closed says the app is quitting, and the chats are kept as they are.
	closed bool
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
	if h.closed {
		return
	}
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
		c, blocks, changes, ok := h.chats.kept(id)
		if !ok {
			continue
		}
		err := h.store.SetChat(toChat(c, blocks))
		if err == nil && changes != nil {
			err = h.store.SetChanges(id, changes)
		}
		if err != nil {
			slog.Warn("couldn't save a chat", "chat", id, "error", err)
		}
	}
}

// close keeps the chats as they are now, so a reply that's cut off by quitting
// is kept as one, to carry on, rather than as one the person stopped.
func (h *history) close() {
	h.flush()
	h.mu.Lock()
	h.closed = true
	h.mu.Unlock()
}

// restarted is the notice in a reply that quitting cut off, where it carries
// on, and cutOff the error if it was cut off again before it got anywhere, so
// what makes the app quit isn't tried each time it starts.
const (
	restarted = "Ollama restarted and carried on"
	cutOff    = "Ollama quit before this was finished."
)

// list returns the chats kept, as the lists show them.
func (h *history) list() []Summary {
	kept, err := h.store.Chats()
	if err != nil {
		slog.Warn("couldn't list the chats", "error", err)
		return nil
	}
	list := make([]Summary, 0, len(kept))
	for _, c := range kept {
		s := Summary{ID: c.ID, Title: c.Title, Folder: c.Folder, Model: c.Model, Started: c.CreatedAt, Updated: c.CreatedAt, Pinned: c.Pinned, Archived: c.Archived}
		_, s.From = madeFrom(c.Folder)
		// It's about to carry on.
		if c.Cut {
			s.Status = "working"
		}
		if len(c.Messages) > 0 {
			if s.Title == "" {
				s.Title = gist(c.Messages[0].Content)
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

// read returns a kept chat, its blocks, what the model sees of it, and the
// files it changed.
func (h *history) read(id string) (chat, []Block, []api.Message, []store.Change, error) {
	c, err := h.store.Chat(id)
	if err != nil {
		return chat{}, nil, nil, nil, err
	}
	changes, err := h.store.Changes(id)
	if err != nil {
		slog.Warn("couldn't read the files a chat changed", "chat", id, "error", err)
	}
	info := chat{ID: c.ID, Title: c.Title, Folder: c.Folder, Created: c.CreatedAt, Updated: c.CreatedAt, Pinned: c.Pinned, Archived: c.Archived}
	if len(c.Messages) > 0 {
		info.First = gist(c.Messages[0].Content)
	}
	for _, m := range c.Messages {
		if m.Model != "" {
			info.Model = m.Model
		}
		if m.UpdatedAt.After(info.Updated) {
			info.Updated = m.UpdatedAt
		}
		if m.Role == store.CutRole {
			info.Status = "cut"
		}
	}
	return info, toBlocks(c.Messages, visited(c)), earlier(c.Messages), changes, nil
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
	// Kept is Block.kept.
	Kept *int `json:"kept,omitempty"`
}

func raw(v any) *json.RawMessage {
	data, _ := json.Marshal(v)
	r := json.RawMessage(data)
	return &r
}

// toChat is what the database keeps of a chat.
func toChat(c chat, blocks []Block) store.Chat {
	chat := store.Chat{ID: c.ID, Title: c.Title, CreatedAt: c.Created, Folder: c.Folder, Pinned: c.Pinned, Archived: c.Archived}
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
		case "notice":
			m.ToolResult = raw(toolResult{State: b.State, Output: b.Output, Kept: b.kept})
		}
		chat.Messages = append(chat.Messages, m)
	}
	if c.Status == "working" || c.Status == "waiting" {
		now := time.Now()
		chat.Messages = append(chat.Messages, store.Message{Role: store.CutRole, Model: c.Model, CreatedAt: now, UpdatedAt: now})
	}
	return chat
}

// toBlocks turns a chat's messages back into blocks: the ones this app
// keeps, and the ones the Ollama app kept before it, whose turns get the
// end block it didn't keep.
func toBlocks(messages []store.Message, web pages) []Block {
	var blocks []Block
	add := func(b Block, at time.Time) {
		if !at.IsZero() {
			b.Time = at.UnixMilli()
		}
		blocks = append(blocks, b)
	}
	var model string
	var replied time.Time
	// The calls of the last message that has some, whose results come next.
	var calls []int
	end := func() {
		if n := len(blocks); n > 0 && !slices.Contains([]string{"user", "end", "notice"}, blocks[n-1].Kind) {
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
				if m.ThinkingTimeStart != nil && m.ThinkingTimeEnd != nil {
					at = *m.ThinkingTimeStart
				}
				add(Block{Kind: "thinking", Text: m.Thinking, Model: m.Model}, at)
				if m.ThinkingTimeEnd != nil {
					at = *m.ThinkingTimeEnd
				}
			}
			if m.Content != "" {
				add(Block{Kind: "text", Text: web.link(m.Content), Model: m.Model}, at)
			}
			if len(m.ToolCalls) > 0 {
				calls = nil
			}
			for _, call := range m.ToolCalls {
				b := Block{Kind: "tool", Name: call.Function.Name, State: "done"}
				json.Unmarshal([]byte(call.Function.Arguments), &b.Args)
				if raw, ok := call.Function.Result.(*json.RawMessage); ok && raw != nil {
					var r toolResult
					if json.Unmarshal(*raw, &r) == nil && r.State != "" {
						b.State, b.Output, b.Patch = leftOff(r.State), r.Output, r.Patch
					} else {
						b.Output = clip(string(*raw))
					}
				} else {
					calls = append(calls, len(blocks))
				}
				add(b, at)
			}
		case "tool":
			// What a call from before returned goes with the call. They came
			// back in order.
			if len(calls) == 0 {
				break
			}
			b := &blocks[calls[0]]
			calls = calls[1:]
			output := m.Content
			if output == "" && m.ToolResult != nil {
				output = string(*m.ToolResult)
			}
			if m.ToolResult == nil && strings.HasPrefix(output, "Error: ") {
				b.State = "failed"
			}
			b.Output = clip(output)
			web.name(b)
		case "error":
			b := Block{Kind: "error", Text: m.Content}
			if m.ToolResult != nil {
				var p Problem
				if json.Unmarshal(*m.ToolResult, &p) == nil && p.Kind != "" {
					b.Problem = &p
				}
			}
			add(b, at)
		case "notice":
			b := Block{Kind: "notice", Text: m.Content, State: "done"}
			if m.ToolResult != nil {
				var r toolResult
				if json.Unmarshal(*m.ToolResult, &r) == nil {
					b.State, b.Output, b.kept = leftOff(r.State), r.Output, r.Kept
				}
			}
			add(b, at)
		case "end":
			add(Block{Kind: "end", Model: m.Model, Local: m.Model != "" && !catalog.IsCloud(m.Model)}, at)
		case store.CutRole:
			if n := len(blocks); n > 0 && blocks[n-1].Text == restarted {
				add(Block{Kind: "error", Text: cutOff}, at)
				break
			}
			add(Block{Kind: "notice", State: "done", Text: restarted}, at)
		}
	}
	end()
	return blocks
}

// pages are what gpt-oss had open on the web in a chat the Ollama app kept,
// which had browser tools for it alone. Its calls and citations number them.
type pages struct {
	Stack []string `json:"page_stack"`
	ByURL map[string]struct {
		Title string         `json:"title"`
		Links map[int]string `json:"links"`
	} `json:"url_to_page"`
}

// visited reads the pages from the chat, or from its last call that has them,
// where the app kept them at first.
func visited(c *store.Chat) (p pages) {
	if json.Unmarshal(c.BrowserState, &p) == nil && len(p.Stack) > 0 {
		return p
	}
	for _, m := range slices.Backward(c.Messages) {
		if m.Role == "tool" && m.ToolResult != nil && json.Unmarshal(*m.ToolResult, &p) == nil && len(p.Stack) > 0 {
			return p
		}
	}
	return pages{}
}

// url is the address of a page by its number, if it's one on the web.
func (p pages) url(n int) string {
	if n >= 0 && n < len(p.Stack) && strings.HasPrefix(p.Stack[n], "http") {
		return p.Stack[n]
	}
	return ""
}

// citations are where gpt-oss cites pages, as in 【1†L2-L4】【3†L1】.
var (
	citations = regexp.MustCompile(` ?(?:【\d+†[^】]*】)+`)
	citation  = regexp.MustCompile(`【(\d+)†`)
)

// link is a reply with its citations as links. One of something that isn't on
// the web, such as a search's results, is left out.
func (p pages) link(text string) string {
	return citations.ReplaceAllStringFunc(text, func(run string) string {
		var links, last string
		for _, m := range citation.FindAllStringSubmatch(run, -1) {
			n, _ := strconv.Atoi(m[1])
			if u := p.url(n); u != "" && u != last {
				links += fmt.Sprintf(" [[%d]](<%s>)", n, u)
				last = u
			}
		}
		return links
	})
}

// opened is how the result of opening a page starts: its number, title and
// address.
var opened = regexp.MustCompile(`^\[\d+\] (.*?)\((https?://.*)\)\n`)

// name has a call of one of the browser tools as the one this app has for it:
// a search, or reading a page.
func (p pages) name(b *Block) {
	switch b.Name {
	case "browser.search":
		b.Name = "web_search"
		query, _ := b.Args["query"].(string)
		links := p.ByURL["search_results_"+query].Links
		var found strings.Builder
		for i := range len(links) {
			fmt.Fprintf(&found, "%d. %s\n   URL: %s\n", i+1, cmp.Or(p.ByURL[links[i]].Title, links[i]), links[i])
		}
		b.Output = cmp.Or(found.String(), b.Output)
	case "browser.open":
		b.Name = "web_fetch"
		if m := opened.FindStringSubmatch(b.Output); m != nil {
			b.Args, b.Output = map[string]any{"url": m[2]}, "Title: "+m[1]+"\n\n"+b.Output[len(m[0]):]
		}
	case "browser.find":
		b.Name = "web_fetch"
		n, _ := b.Args["cursor"].(float64)
		b.Args = map[string]any{"url": p.url(int(n))}
	}
}

// leftOff is how a step that was kept ended. One that still ran, or waited for
// the person, as the app went was never finished.
func leftOff(state string) string {
	if state == "running" || state == "waiting" {
		return "skipped"
	}
	return state
}

// earlier is what the model sees of a kept chat that carries on: what the
// person said, with their files as a message sends them, the replies, the
// calls this app kept and what came of them. Without the calls, a model takes
// it that saying it did something is how it's done. Where the conversation was
// summarized, the summary stands for what came before. A file kept by its path
// is read again, or if it's gone, its image's small copy is what's left.
func earlier(kept []store.Message) []api.Message {
	var messages []api.Message
	for _, m := range kept {
		switch {
		case m.Role == "notice" && m.ToolResult != nil:
			var r toolResult
			if json.Unmarshal(*m.ToolResult, &r) == nil && r.State == "done" && r.Output != "" {
				messages = summarized(messages, r)
			}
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
		case m.Role == "assistant" && len(m.ToolCalls) > 0:
			for _, call := range m.ToolCalls {
				messages = append(messages, called(call, fmt.Sprintf("kept_%d", len(messages)))...)
			}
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

// summarized is a conversation once all but the latest of the person's
// messages, and what came after them, have been summarized. If none were kept,
// the last one is still there, to say what the work was for.
func summarized(messages []api.Message, r toolResult) []api.Message {
	kept := 1
	if r.Kept != nil {
		kept = *r.Kept
	}
	at := len(messages)
	for n := max(kept, 1); at > 0 && n > 0; {
		if at--; messages[at].Role == "user" {
			n--
		}
	}
	latest := slices.Clone(messages[at:])
	summary := agent.CompactionSummaryMessages(r.Output, false)
	if kept == 0 && len(latest) > 0 {
		return append(latest[:1], summary...)
	}
	return append(summary, latest...)
}

// maxKeptOutput is how much of what a call gave the model sees again once the
// chat is read back.
const maxKeptOutput = 2000

// called is a call this app kept, and what came of it, as the model saw
// them, or nothing for one the Ollama app kept before.
func called(call store.ToolCall, id string) []api.Message {
	kept, ok := call.Function.Result.(*json.RawMessage)
	var r toolResult
	if !ok || kept == nil || json.Unmarshal(*kept, &r) != nil || r.State == "" {
		return nil
	}
	c := api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: call.Function.Name}}
	if err := json.Unmarshal([]byte(call.Function.Arguments), &c.Function.Arguments); err != nil {
		return nil
	}
	output := r.Output
	if len(output) > maxKeptOutput {
		output = strings.ToValidUTF8(output[:maxKeptOutput], "") + "\n[The rest is left out.]"
	}
	return []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{c}},
		{Role: "tool", ToolName: c.Function.Name, ToolCallID: id, Content: cmp.Or(output, leftOff(r.State))},
	}
}
