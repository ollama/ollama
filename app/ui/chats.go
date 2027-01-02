//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"errors"
	"net/url"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
)

// Block is one part of a transcript. Kind is one of:
//
//   - user: what the person sent
//   - text, thinking: what the model wrote
//   - tool: a tool call. State is waiting while it waits for the person,
//     then running, done, failed, denied or skipped, or stopped for a
//     command the person stopped.
//   - error: what went wrong. Problem is set when the person can do
//     something about it, such as sign in.
//   - notice: something the app did, such as summarize the conversation.
//     State is running, done or failed, and Output says more.
//   - end: closes a reply, and says which model wrote it and what files it
//     changed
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
	// Problem is set on an error block, or a web call that failed, when the
	// person can do something about it.
	Problem *Problem `json:"problem,omitempty"`
	// Files are what a user block's message came with.
	Files []Attached `json:"files,omitempty"`
	// Always says what always allowing a waiting call covers, or is empty
	// if it can only be allowed once.
	Always string `json:"always,omitempty"`
	// Changes are the files the reply an end block closes changed.
	Changes []Changed `json:"changes,omitempty"`
	// Away says a command went on in the background.
	Away bool `json:"away,omitempty"`
	// told says the model was told where a user block's files are, and missed
	// that it hasn't got the message, and won't if its reply stops or fails first.
	told, missed bool
	// effort is the thinking choice sent with a user message.
	effort string
	// kept is how many of the person's latest messages the model still sees
	// in full after a notice that the ones before were summarized, or noneKept.
	kept *int
	// Stats are how the reply an end block closes went.
	Stats *Stats `json:"stats,omitempty"`
}

// Review is what Auto review said about a tool call.
type Review struct {
	Model     string `json:"model"`
	Outcome   string `json:"outcome"`
	Risk      string `json:"risk_level,omitempty"`
	Rationale string `json:"rationale"`
}

// Problem is something that went wrong that the person can do something
// about: Kind is catalog.Problem's, and the rest says it in words, with a
// link to fix it if there is one.
type Problem struct {
	Kind string `json:"kind"`
	// Model is the one that failed.
	Model string `json:"model,omitempty"`
	catalog.Notice
}

// Summary is a chat as the page's lists show it.
type Summary struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Folder string `json:"folder,omitempty"`
	Model  string `json:"model,omitempty"`
	Effort string `json:"effort,omitempty"`
	Mode   string `json:"mode"`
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
	// Pinned chats stay at the top of the list, and Archived ones are out of
	// it, until the person sends one a message.
	Pinned   bool `json:"pinned,omitempty"`
	Archived bool `json:"archived,omitempty"`
	// Incognito chats aren't kept or listed.
	Incognito bool `json:"incognito,omitempty"`
	// Empty chats have nothing said in them yet, and aren't listed.
	Empty bool `json:"empty,omitempty"`
	// Changed counts the files its replies changed, or in a Git repository,
	// the files changed since the last commit, and Branch is the branch it's
	// on there.
	Changed int    `json:"changed,omitempty"`
	Branch  string `json:"branch,omitempty"`
	// Worktree says a chat that hasn't begun is to work in a worktree of its
	// folder, and From is the folder a chat's worktree was made from. Gone says
	// its folder isn't there anymore.
	Worktree bool   `json:"worktree,omitempty"`
	From     string `json:"from,omitempty"`
	Gone     bool   `json:"gone,omitempty"`
	// Downloading says its model is downloading, to answer.
	Downloading bool `json:"downloading,omitempty"`
	// Naming tells the page to show "New chat" while waiting for the first title.
	Naming bool `json:"naming,omitempty"`
	// Context is how full the model's window is, once it has replied.
	Context *Context `json:"context,omitempty"`
}

// Context is how much of what a model can see a conversation takes, in
// tokens. Earlier messages are summarized once it reaches Limit.
type Context struct {
	Used   int `json:"used"`
	Window int `json:"window"`
	Limit  int `json:"limit"`
}

func newContext(used, window int) Context {
	return Context{Used: used, Window: window, Limit: int(float64(window) * agent.ResolveCompactionThreshold(0))}
}

// Notice is something to tell the person while they're elsewhere: a chat
// finished, or needs them.
type Notice struct {
	Chat, Title, Body string
}

// Transcript is a chat and its blocks.
type Transcript struct {
	Chat   Summary `json:"chat"`
	Blocks []Block `json:"blocks"`
	// Queued are messages the model hasn't got to yet.
	Queued []Queued `json:"queued"`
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
	// Mode controls how this chat reviews tool calls. Its zero value is Ask.
	Mode agent.ApprovalMode
	// Status is working, waiting (for the person), done, failed or stopped,
	// or empty before the first message.
	Status  string
	Created time.Time
	Updated time.Time
	// Pinned and Archived are as in Summary.
	Pinned, Archived bool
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
	// saved is told when a chat changes, and whether its messages changed too.
	saved func(id string, messages bool)
	ended func(id string)
	// tell tells the person something while they're elsewhere.
	tell func(Notice)
	// awake keeps the computer awake, or lets it sleep, and up says which.
	awake func(on bool)
	up    bool

	client steady
	// signedOut says the person isn't signed in to ollama.com.
	signedOut func() bool
	// fetch downloads a model, and waits for it.
	fetch func(ctx context.Context, model string) error
	// web says whether chats may search the web and read pages, which goes
	// through ollama.com.
	web func() bool

	mu    sync.Mutex
	views map[string]*view
	// deleted holds a chat until the page takes back its deletion or lets
	// the offer to undo it expire.
	deleted map[string]*view
	// prefs are as last set.
	prefs Prefs
}

// A reply grows one delta at a time. Keep the block's index since appending
// to the transcript can move its backing array.
type writingBlock struct {
	index int
	text  strings.Builder
}

// view is one chat.
type view struct {
	info   chat
	blocks []Block
	next   int
	// writing is the text or thinking block the model is adding to, and
	// calls maps the turn's tool call IDs to their blocks.
	writing *writingBlock
	calls   map[string]string
	note    string
	// incognito says the chat is never kept, and the lists leave it out.
	incognito bool
	// noWeb says the person skipped what using the web needs, so the chat goes
	// on without it.
	noWeb bool
	// auto lets the model name the chat and titled says it already has a name.
	// naming hides the first message only until the first attempt ends.
	auto, titled, naming bool
	// repo says its folder is in a Git repository, where uncommitted files
	// have changed since the last commit, and looking that it's about to
	// look again.
	repo        bool
	uncommitted int
	looking     bool
	// branch is the Git branch its folder is on, if it's in a repository,
	// and gone says the folder isn't there anymore.
	branch string
	gone   bool
	// worktree says a chat that hasn't begun is to work in a worktree of its
	// folder, and from is the folder its worktree was made from.
	worktree bool
	from     string
	// jobs are its commands that are running, by their blocks.
	jobs map[string]*job
	// stats are the reply's so far, as in Block.
	stats *Stats
	conversation
}

func newChats(events *Events, saved func(string, bool), client *api.Client, web func() bool) *chats {
	return &chats{events: events, saved: saved, client: steady{client, semaphore.NewWeighted(everything)}, web: web, views: make(map[string]*view), deleted: make(map[string]*view)}
}

// finish closes a reply, with the files it changed.
func (cs *chats) finish(v *view) {
	v.writing = nil
	for i := range v.blocks {
		if b := &v.blocks[i]; (b.Kind == "tool" || b.Kind == "notice") && (b.State == "running" || b.State == "waiting") && !v.away(b.ID) {
			// One the person stopped, with the reply, did run.
			stopped := b.Kind == "tool" && b.State == "running" && v.info.Status == "stopped"
			b.State = "skipped"
			if stopped {
				b.State = "stopped"
			}
			cs.emit(v, b)
		}
	}
	if n := len(v.blocks); n > 0 && v.blocks[n-1].Kind == "end" {
		return
	}
	cs.add(v, Block{Kind: "end", Model: v.info.Model, Local: !catalog.IsCloud(v.info.Model), Stats: v.stats, Changes: v.settled()})
	v.stats = nil
}

// end closes a turn, and notes how it went for the list: the start of
// the answer, that it stopped, or what went wrong. The person hears.
func (cs *chats) end(v *view) {
	cs.finish(v)
	cs.look(v)
	switch v.info.Status {
	case "done":
		v.note = firstLine(v.info.Answer)
		if cs.ended != nil {
			go cs.ended(v.info.ID)
		}
	case "stopped":
		v.note, v.naming = "Stopped", false
	default:
		v.note, v.naming = "Didn't finish", false
		for i := len(v.blocks) - 1; i >= 0; i-- {
			if v.blocks[i].Kind == "error" {
				v.note = firstLine(v.blocks[i].Text)
				break
			}
		}
	}
	switch {
	case v.info.Status == "stopped" || len(v.queue) > 0:
	default:
		cs.notify(v, cmp.Or(gist(v.note), "Finished"))
	}
}

// notify tells the person about a chat, if the app can. What's said in an
// incognito chat stays in it.
func (cs *chats) notify(v *view, body string) {
	if cs.tell == nil {
		return
	}
	n := Notice{Chat: v.info.ID, Title: title(v.info), Body: body}
	if v.incognito {
		n.Title, n.Body = "Incognito chat", "Finished"
		if v.info.Status == "waiting" {
			n.Body = "Needs you"
		}
	}
	go cs.tell(n)
}

// load shows a chat from history, with its blocks and what the model sees of
// it, unless it's here already.
func (cs *chats) load(c chat, blocks []Block, messages []api.Message) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.views[c.ID] != nil {
		return
	}
	v := &view{info: c, blocks: blocks, next: len(blocks), calls: make(map[string]string)}
	for i := range v.blocks {
		b := &v.blocks[i]
		b.ID = "b" + strconv.Itoa(i+1)
		if b.Kind == "user" {
			v.said = append(v.said, &said{block: b.ID})
		}
	}
	v.messages = messages
	v.approvals.SetMode(c.Mode)
	_, v.from = madeFrom(c.Folder)
	cs.views[c.ID] = v
	cs.look(v)
}

// snapshot returns a chat's transcript, with the seq it's current to.
func (cs *chats) snapshot(id string) (Snapshot, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return Snapshot{}, false
	}
	cs.look(v)
	return Snapshot{Transcript: v.transcript(), Seq: cs.events.Seq()}, true
}

// kept copies blocks only when saving messages. Empty chats aren't kept.
func (cs *chats) kept(id string, messages bool) (chat, []Block, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || v.incognito || !slices.ContainsFunc(v.blocks, func(b Block) bool { return b.Kind == "user" }) {
		return chat{}, nil, false
	}
	if !messages {
		return v.info, nil, true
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

// reuseEmpty returns a blank chat for New Chat. As with a new chat, start
// in the usual folder and require an explicit choice to use Auto.
func (cs *chats) reuseEmpty(incognito bool) (Summary, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	for _, v := range cs.views {
		if s := v.summary(); s.Empty && s.Incognito == incognito {
			if v.info.Mode != agent.ApprovalModeReview {
				v.setMode(agent.ApprovalModeReview)
				cs.changed(v)
			}
			cs.move(v, ownFolder())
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

// rename names a chat, as the person says, or as its model does for what was said
// up to a block, which doesn't change a name of theirs. If that block is gone, the
// name is for what an edit replaced.
func (cs *chats) rename(id, title, upTo string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || upTo != "" && (!v.auto || v.block(upTo) == nil) {
		return
	}
	v.auto = v.auto && upTo != ""
	v.titled, v.naming = true, false
	v.info.Title = cut(firstLine(title), 60)
	cs.changed(v)
	cs.save(v, false)
}

// mark pins or archives a chat, or undoes that. One that's archived isn't
// pinned, and one that's working can't be archived.
func (cs *chats) mark(id string, pinned, archived bool) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return errors.New("that chat is gone")
	}
	if archived && (v.turn != nil || len(v.jobs) > 0) {
		return errWorking
	}
	v.info.Pinned, v.info.Archived = pinned && !archived, archived
	cs.changed(v)
	cs.save(v, false)
	return nil
}

// named says a chat's model has named it, or won't.
func (cs *chats) named(id string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil && v.naming {
		v.naming = false
		cs.changed(v)
	}
}

// A stopped turn reveals the first message but leaves the chat to be named.
func (v *view) needsName() bool {
	return v.auto && !v.titled && !v.incognito
}

// nameless returns a chat for its model to name, if it's time: after each of
// the first few messages in it, until it has a name.
func (cs *chats) nameless(id string) (Snapshot, bool) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || !v.needsName() {
		return Snapshot{}, false
	}
	said := 0
	for _, b := range v.blocks {
		if b.Kind == "user" && !b.missed {
			said++
		}
	}
	return Snapshot{Transcript: v.transcript()}, said >= 1 && said <= 5
}

// The methods below expect the lock held.

func (cs *chats) changed(v *view) {
	cs.events.Emit("chat.changed", map[string]any{"chat": v.summary()})
	cs.stir()
}

// stir keeps the computer awake while a chat works. While all there is waits
// for the person, or runs in the background, it may sleep.
func (cs *chats) stir() {
	working := false
	for _, v := range cs.views {
		working = working || v.turn != nil && v.info.Status == "working"
	}
	if cs.awake != nil && cs.up != working {
		cs.up = working
		cs.awake(working)
	}
}

// replaced tells the page a chat's blocks aren't the ones it had.
func (cs *chats) replaced(v *view) {
	cs.events.Emit("chat.replaced", map[string]any{"id": v.info.ID, "blocks": v.pageBlocks()})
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
	cs.events.Emit("chat.block", map[string]any{"id": v.info.ID, "block": b.forPage()})
	cs.dirty(v)
}

// dirty says a chat's transcript changed, so history keeps it.
func (cs *chats) dirty(v *view) {
	cs.save(v, true)
}

func (cs *chats) save(v *view, messages bool) {
	if !v.incognito && cs.saved != nil {
		cs.saved(v.info.ID, messages)
	}
}

// write adds what the model wrote to its text or thinking block.
func (cs *chats) write(v *view, kind, delta string) {
	if delta == "" {
		return
	}
	if v.writing == nil || v.blocks[v.writing.index].Kind != kind {
		cs.add(v, Block{Kind: kind})
		v.writing = &writingBlock{index: len(v.blocks) - 1}
	}
	b := &v.blocks[v.writing.index]
	v.writing.text.WriteString(delta)
	b.Text = v.writing.text.String()
	cs.events.Emit("chat.text", map[string]any{"id": v.info.ID, "block": b.ID, "delta": delta})
	cs.dirty(v)
}

// tool sets a tool call's block to state, adding the block the first time
// the call comes up. always is the block's Always.
func (cs *chats) tool(v *view, id, name string, args map[string]any, state string, review *Review, always string) *Block {
	v.writing = nil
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

// at is where a block is in a chat, or -1 if it isn't.
func (v *view) at(id string) int {
	return slices.IndexFunc(v.blocks, func(b Block) bool { return b.ID == id })
}

func (v *view) block(id string) *Block {
	if i := v.at(id); i >= 0 {
		return &v.blocks[i]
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
	s := Summary{
		ID: c.ID, Title: title(c), Folder: c.Folder, Model: c.Model, Effort: c.Effort, Mode: c.Mode.String(),
		Local: c.Model != "" && !catalog.IsCloud(c.Model), Status: c.Status, Note: v.note, Actions: actions,
		Started: c.Created, Updated: c.Updated, Incognito: v.incognito, Changed: v.filesChanged(),
		Pinned: c.Pinned, Archived: c.Archived, Empty: c.Status == "" && len(v.blocks) == 0,
	}
	if v.repo {
		s.Changed = v.uncommitted
	}
	s.Branch, s.Gone, s.Worktree, s.From = v.branch, v.gone, v.worktree, v.from
	s.Naming = v.naming
	s.Downloading = v.turn != nil && v.turn.downloading
	if v.used > 0 && v.window > 0 {
		c := newContext(v.used, v.window)
		s.Context = &c
	}
	return s
}

func (v *view) transcript() Transcript {
	return Transcript{Chat: v.summary(), Blocks: v.pageBlocks(), Queued: v.queuedUp()}
}

// Limit tool results only in the page's copy. History needs the full output.
func (b Block) forPage() Block {
	if b.Kind == "tool" {
		b.Output = clip(b.Output)
	}
	return b
}

func (v *view) pageBlocks() []Block {
	blocks := make([]Block, len(v.blocks))
	for i := range v.blocks {
		blocks[i] = v.blocks[i].forPage()
	}
	return blocks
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
// list: "Run rm -rf build".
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
	case "bash", "powershell":
		if c := command(args); c != "" {
			return "Run " + c
		}
		return "Run a command"
	case openFolderName:
		return "Work in " + file(args)
	}
	return "Use " + name
}

// alwaysLabel says what always allowing a call covers, or nothing if it
// can only be allowed once.
func alwaysLabel(call agent.ApprovalToolCall) string {
	if call.ApprovalScope == "" {
		return ""
	}
	if strings.HasPrefix(call.ApprovalScope, editsScope) {
		return "Always allow edits in this chat"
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

// lower starts s with a small letter.
func lower(s string) string {
	r, n := utf8.DecodeRuneInString(s)
	if n == 0 {
		return s
	}
	return string(unicode.ToLower(r)) + s[n:]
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
