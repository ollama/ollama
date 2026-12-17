//go:build windows || darwin

package ui

import (
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
)

// Block is one part of a transcript. Kind is one of:
//
//   - user: what the person sent
//   - text, thinking: what the model wrote
//   - tool: a tool call. State is waiting while it waits for the person,
//     then running, done, failed, denied or skipped.
//   - error: what went wrong. Problem is set when the person can do
//     something about it, such as sign in.
//   - end: closes a turn and says which model ran it
type Block struct {
	ID   string `json:"id"`
	Kind string `json:"kind"`
	// Time is when the block began, in Unix milliseconds.
	Time   int64          `json:"time,omitempty"`
	Text   string         `json:"text,omitempty"`
	Name   string         `json:"name,omitempty"`
	Args   map[string]any `json:"args,omitempty"`
	State  string         `json:"state,omitempty"`
	Output string         `json:"output,omitempty"`
	Review *Review        `json:"review,omitempty"`
	Patch  string         `json:"patch,omitempty"`
	Model  string         `json:"model,omitempty"`
	Local  bool           `json:"local,omitempty"`
	// Problem is set on an error block the person can do something about.
	Problem *Problem `json:"problem,omitempty"`
	// Files are what a user block's message came with.
	Files []Attached `json:"files,omitempty"`
	// Always says what always allowing a waiting call covers, or is empty
	// if it can only be allowed once.
	Always string `json:"always,omitempty"`
}

// Review is what Auto review said about a tool call.
type Review struct {
	Model     string `json:"model"`
	Outcome   string `json:"outcome"`
	Risk      string `json:"risk_level,omitempty"`
	Rationale string `json:"rationale"`
}

// Problem is something wrong with Ollama's cloud that the person can do
// something about: Kind is signin, plan, billing or limit, and the rest says
// it in words, with a link to fix it.
type Problem struct {
	Kind string `json:"kind"`
	catalog.Notice
}

// Summary is a chat as the page's lists show it.
type Summary struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Folder string `json:"folder,omitempty"`
	Model  string `json:"model,omitempty"`
	// Local says the model runs on this computer rather than in the cloud.
	Local bool `json:"local,omitempty"`
	// Status is working, waiting (for the person), done, failed or stopped,
	// or empty before the first message and for chats from history.
	Status string `json:"status,omitempty"`
	// Note says what a chat is doing, what it found, or why it didn't
	// finish. Actions counts its tool calls.
	Note    string    `json:"note,omitempty"`
	Actions int       `json:"actions,omitempty"`
	Started time.Time `json:"started"`
	Updated time.Time `json:"updated"`
	// Incognito chats aren't kept or listed.
	Incognito bool `json:"incognito,omitempty"`
}

// Transcript is a chat and its blocks.
type Transcript struct {
	Chat   Summary `json:"chat"`
	Blocks []Block `json:"blocks"`
}

// Snapshot is a chat's transcript as of event Seq. Events after Seq change
// it.
type Snapshot struct {
	Transcript
	Seq uint64 `json:"seq"`
}

// chat is what a chat is, apart from its transcript.
type chat struct {
	ID     string
	Title  string
	Folder string
	Model  string
	// Effort is how hard the model thinks: off, on, or one of its levels.
	// Empty leaves the model's default.
	Effort string
	// Status is working, waiting (for the person), done, failed or stopped,
	// or empty before the first message.
	Status  string
	Created time.Time
	Updated time.Time
	// First is the first message, which names the chat until it has a
	// title.
	First string
	// Answer is what the last turn wrote after its last tool call.
	Answer string
}

// chats holds every chat open here: its transcript as blocks, what the
// model sees of it, and the turn going on, which turns.go runs. Each change
// is told to the page as a numbered event, emitted with the lock held, so a
// snapshot and the seq it's current to always agree.
type chats struct {
	events *Events
	// saved is told when a chat's transcript changes, so it's kept, and
	// ended when a turn in it ends well.
	saved func(id string)
	ended func(id string)

	client *api.Client
	// about tells the model about the person, such as their name.
	about string
	// web says whether chats may search the web and read pages, which goes
	// through ollama.com.
	web func() bool

	mu    sync.Mutex
	views map[string]*view
}

// view is one chat.
type view struct {
	info   chat
	blocks []Block
	next   int
	// writing is the text or thinking block the model is adding to, and
	// calls maps the turn's tool call IDs to their blocks.
	writing string
	calls   map[string]string
	note    string
	// incognito says the chat is never kept, and the lists leave it out.
	incognito bool
	conversation
}

func newChats(events *Events, saved func(string), client *api.Client, about string, web func() bool) *chats {
	return &chats{events: events, saved: saved, client: client, about: about, web: web, views: make(map[string]*view)}
}

// end closes a turn, and notes how it went for the sidebar: the start of
// the answer, that it stopped, or what went wrong.
func (cs *chats) end(v *view) {
	v.writing = ""
	for i := range v.blocks {
		if b := &v.blocks[i]; b.Kind == "tool" && (b.State == "running" || b.State == "waiting") {
			b.State = "skipped"
			cs.emit(v, b)
		}
	}
	cs.add(v, Block{Kind: "end", Model: v.info.Model, Local: !catalog.IsCloud(v.info.Model)})
	switch v.info.Status {
	case "done":
		v.note = firstLine(v.info.Answer)
		if cs.ended != nil {
			go cs.ended(v.info.ID)
		}
	case "stopped":
		v.note = "Stopped"
	default:
		v.note = "Didn't finish"
		for i := len(v.blocks) - 1; i >= 0; i-- {
			if v.blocks[i].Kind == "error" {
				v.note = firstLine(v.blocks[i].Text)
				break
			}
		}
	}
}

// load shows a chat from history, with its blocks and what the model sees
// of it, unless it's here already.
func (cs *chats) load(c chat, blocks []Block, messages []api.Message) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.views[c.ID] != nil {
		return
	}
	v := &view{info: c, blocks: blocks, next: len(blocks), calls: make(map[string]string)}
	for i := range v.blocks {
		v.blocks[i].ID = "b" + strconv.Itoa(i+1)
	}
	v.messages = messages
	cs.views[c.ID] = v
}

// snapshot returns a chat's transcript, with the seq it's current to.
func (cs *chats) snapshot(id string) (Snapshot, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return Snapshot{}, false
	}
	return Snapshot{Transcript: v.transcript(), Seq: cs.events.Seq()}, true
}

// kept returns what history keeps of a chat: its title, when it began, and
// its blocks. Chats with nothing said yet aren't kept.
func (cs *chats) kept(id string) (chat, []Block, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || v.incognito || !slices.ContainsFunc(v.blocks, func(b Block) bool { return b.Kind == "user" }) {
		return chat{}, nil, false
	}
	return v.info, slices.Clone(v.blocks), true
}

// open lists the chats open here, without incognito chats.
func (cs *chats) open() []Summary {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	var list []Summary
	for _, v := range cs.views {
		if !v.incognito {
			list = append(list, v.summary())
		}
	}
	return list
}

// empty returns a chat with no messages yet, incognito or not, other than
// the main chat, if there is one.
func (cs *chats) empty(incognito bool, main string) (Summary, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	for id, v := range cs.views {
		if id != main && v.incognito == incognito && len(v.blocks) == 0 && v.info.Status == "" {
			return v.summary(), true
		}
	}
	return Summary{}, false
}

func (cs *chats) summary(id string) (Summary, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil {
		return v.summary(), true
	}
	return Summary{}, false
}

// rename names a chat.
func (cs *chats) rename(id, title string) bool {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return false
	}
	v.info.Title = cut(firstLine(title), 60)
	cs.changed(v)
	cs.dirty(v)
	return true
}

// The methods below expect the lock held.

func (cs *chats) changed(v *view) {
	cs.events.Emit("chat.changed", map[string]any{"chat": v.summary()})
}

// add appends a block and tells the page.
func (cs *chats) add(v *view, b Block) *Block {
	v.next++
	b.ID = "b" + strconv.Itoa(v.next)
	if b.Time == 0 {
		b.Time = time.Now().UnixMilli()
	}
	v.blocks = append(v.blocks, b)
	added := &v.blocks[len(v.blocks)-1]
	cs.emit(v, added)
	return added
}

// emit tells the page a block's new state.
func (cs *chats) emit(v *view, b *Block) {
	cs.events.Emit("chat.block", map[string]any{"id": v.info.ID, "block": b})
	cs.dirty(v)
}

// dirty says a chat's transcript changed, so history keeps it.
func (cs *chats) dirty(v *view) {
	if !v.incognito && cs.saved != nil {
		cs.saved(v.info.ID)
	}
}

// write adds what the model wrote to its text or thinking block.
func (cs *chats) write(v *view, kind, delta string) {
	if delta == "" {
		return
	}
	b := v.block(v.writing)
	if b == nil || b.Kind != kind {
		b = cs.add(v, Block{Kind: kind})
		v.writing = b.ID
	}
	b.Text += delta
	cs.events.Emit("chat.text", map[string]any{"id": v.info.ID, "block": b.ID, "delta": delta})
	cs.dirty(v)
}

// tool sets a tool call's block to state, adding the block the first time
// the call comes up. always is the block's Always.
func (cs *chats) tool(v *view, id, name string, args map[string]any, state string, review *Review, always string) *Block {
	v.writing = ""
	if b := v.block(v.calls[id]); b != nil {
		b.State = state
		b.Always = always
		if review != nil {
			b.Review = review
		}
		cs.emit(v, b)
		return b
	}
	b := cs.add(v, Block{Kind: "tool", Name: name, Args: args, State: state, Review: review, Always: always})
	v.calls[id] = b.ID
	return b
}

func (v *view) block(id string) *Block {
	for i := range v.blocks {
		if v.blocks[i].ID == id {
			return &v.blocks[i]
		}
	}
	return nil
}

func (v *view) summary() Summary {
	actions := 0
	for _, b := range v.blocks {
		if b.Kind == "tool" {
			actions++
		}
	}
	c := v.info
	return Summary{
		ID: c.ID, Title: title(c), Folder: c.Folder, Model: c.Model,
		Local: c.Model != "" && !catalog.IsCloud(c.Model), Status: c.Status, Note: v.note, Actions: actions,
		Started: c.Created, Updated: c.Updated, Incognito: v.incognito,
	}
}

func (v *view) transcript() Transcript {
	return Transcript{Chat: v.summary(), Blocks: append([]Block{}, v.blocks...)}
}

// title is how a chat is named: its title, or its first message.
func title(c chat) string {
	switch {
	case c.Title != "":
		return c.Title
	case c.First != "":
		return c.First
	}
	return "New chat"
}

// doing says what a tool call does, for a chat's note: "Reading cart.js".
func doing(name string, args map[string]any) string {
	switch strings.ToLower(name) {
	case "web_search":
		if q, _ := args["query"].(string); q != "" {
			return "Searching the web for " + q
		}
		return "Searching the web"
	case "web_fetch":
		return "Reading " + site(args)
	case "read":
		return "Reading " + file(args)
	case "edit", "write":
		return "Changing " + file(args)
	case "bash":
		if c := command(args); c != "" {
			return "Running " + c
		}
		return "Running a command"
	}
	return "Working"
}

// asking says what a tool call waiting for the person would do, for the
// sidebar: "Run rm -rf build".
func asking(name string, args map[string]any) string {
	switch strings.ToLower(name) {
	case "web_search":
		if q, _ := args["query"].(string); q != "" {
			return "Search the web for " + q
		}
		return "Search the web"
	case "web_fetch":
		return "Read " + site(args)
	case "read":
		return "Read " + file(args)
	case "write":
		return "Save " + file(args)
	case "edit":
		return "Change " + file(args)
	case "bash":
		if c := command(args); c != "" {
			return "Run " + c
		}
		return "Run a command"
	}
	return "Use " + name
}

// alwaysLabel says what always allowing a call in folder covers, or
// nothing if it can only be allowed once.
func alwaysLabel(call agent.ApprovalToolCall, folder string) string {
	switch {
	case call.ApprovalScope == "":
		return ""
	case call.ApprovalScope == homeScope:
		if home, _ := os.UserHomeDir(); folder != home {
			return "Always allow in " + folder
		}
		return "Always allow in your home folder"
	}
	switch strings.ToLower(call.ToolName) {
	case "bash", "powershell":
		return "Always allow this command"
	case "read", "write", "edit":
		return "Always allow for this file"
	case "skill":
		return "Always allow this skill"
	case "web_search":
		return "Always allow web searches"
	}
	return "Always allow"
}

// file is the name of the file a call works on.
func file(args map[string]any) string {
	p, _ := args["path"].(string)
	return filepath.Base(p)
}

// site is the web page a web_fetch call reads, by its site's name.
func site(args map[string]any) string {
	raw, _ := args["url"].(string)
	if u, err := url.Parse(raw); err == nil && u.Host != "" {
		return strings.TrimPrefix(u.Host, "www.")
	}
	return "a web page"
}

// command is a bash call's command, its first line and at most 80
// characters of it.
func command(args map[string]any) string {
	c, _ := args["command"].(string)
	c, _, _ = strings.Cut(strings.TrimSpace(c), "\n")
	if r := []rune(c); len(r) > 80 {
		c = string(r[:80]) + "…"
	}
	return c
}

func firstLine(s string) string {
	line, _, _ := strings.Cut(strings.TrimSpace(s), "\n")
	return strings.Join(strings.Fields(line), " ")
}

// gist cuts a message to its first line, short enough to list, without
// Markdown's marks.
func gist(text string) string {
	text = strings.NewReplacer("**", "", "__", "", "`", "").Replace(firstLine(text))
	return cut(strings.TrimLeft(text, "# "), 72)
}

// cut keeps the first n characters of s.
func cut(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return strings.TrimSpace(string(r[:n-1])) + "…"
	}
	return s
}

// clip keeps a tool's output to what the page can show.
func clip(s string) string {
	const max = 64 << 10
	if len(s) > max {
		return s[:max] + "\n…"
	}
	return s
}
