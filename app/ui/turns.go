//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/internal/modelref"
)

// Each message a chat is sent is one run of Ollama's agent: the model, with
// the conversation so far, the agent's tools in the chat's folder, and the
// person asked on the page before a tool changes anything.

// conversation is what the model sees of a chat, the turn going on, and
// what's to come.
type conversation struct {
	messages []api.Message
	// whited says the messages' images have been through onWhite.
	whited    bool
	turn      *turn
	approvals agent.ApprovalState
	// said are the person's messages, in step with the user blocks.
	said []*said
	// queue are messages sent while the chat worked, which the model hasn't
	// got to.
	queue []queued
	// past is the chat as it was before a message was edited, until the next
	// message.
	past *past
	// news is what the model hears with the next message, such as that its
	// changes were undone, and heard what it hears at its next step, such
	// as that a command it ran in the background ended.
	news, heard []string
	// used is how much of the model's window the conversation takes, in
	// tokens, or 0 if that isn't known, and system and tools how much of it
	// Ollama's instructions and tools do. speed is how many tokens a second
	// the model wrote in its last reply.
	used, window, system, tools int
	speed                       float64
}

// turn is one message and everything the agent does after it.
type turn struct {
	cancel context.CancelFunc
	done   chan struct{}
	// p are the prefs it runs with, and m is the message it began with.
	p Prefs
	m message
	// waiting are the tool calls waiting for the person, by their blocks.
	waiting map[string]waiting
	// answer is what the model wrote since its last tool call.
	answer  strings.Builder
	failed  bool
	stopped bool
	// notice is the block saying the conversation is being summarized.
	notice string
}

// waiting is a tool call waiting for an answer. scope is what always
// allowing it covers, or empty if it can only be allowed once.
type waiting struct {
	answers chan bool
	scope   string
}

// message is what the person sent: text, the files it came with as the page
// shows them, their paths, the images the model sees, and the files' text.
type message struct {
	text   string
	shown  []Attached
	paths  []string
	images []api.ImageData
	files  string
}

// forModel is the message as the model gets it.
func (m message) forModel() api.Message {
	return api.Message{Role: "user", Content: strings.TrimSpace(m.text + m.files + attachedNote(m.paths)), Images: m.images}
}

// queued is a message sent while the chat worked, with the prefs it was
// sent with.
type queued struct {
	id string
	m  message
	p  Prefs
}

// Queued is a message the model hasn't got to yet, as the page shows it.
// Files have their data once it's taken back.
type Queued struct {
	ID    string     `json:"id"`
	Text  string     `json:"text"`
	Files []outgoing `json:"files,omitempty"`
}

// outgoing is a file for the message box, as the page had it.
type outgoing struct {
	Attached
	Data string `json:"data,omitempty"`
}

// past is a chat before a message was edited, to go back to.
type past struct {
	info     chat
	auto     bool
	note     string
	blocks   []Block
	messages []api.Message
	whited   bool
	said     []*said
	// at is the edited message, of those said, and block its block now.
	// undone are the changes put back with the edit.
	at     int
	block  string
	undone []*change
}

var errNothingWaiting = errors.New("nothing is waiting for approval")

// create starts a chat with no messages yet.
func (cs *chats) create(p Prefs, incognito bool) (Summary, error) {
	if strings.TrimSpace(p.Model) == "" {
		return Summary{}, errors.New("choose a model")
	}
	now := time.Now()
	v := &view{
		info:      chat{ID: uuid.NewString(), Folder: ownFolder(), Model: p.Model, Effort: p.Effort, Created: now, Updated: now},
		calls:     make(map[string]string),
		incognito: incognito,
		auto:      true,
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.views[v.info.ID] = v
	cs.look(v)
	cs.changed(v)
	return v.summary(), nil
}

// send has a chat work on a message, with the prefs as they are now. While
// the chat works, the message waits for the model to get to it, at its next
// step. A call waiting for the person is declined: the message says what
// they want instead.
func (cs *chats) send(id string, m message, p Prefs) error {
	m.text = strings.TrimSpace(m.text)
	if m.text == "" && len(m.shown) == 0 {
		return errors.New("the message is empty")
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	if t := v.turn; t != nil {
		v.next++
		v.queue = append(v.queue, queued{id: "q" + strconv.Itoa(v.next), m: m, p: p})
		cs.queueChanged(v)
		for block, w := range t.waiting {
			delete(t.waiting, block)
			if b := v.block(block); b != nil {
				b.State = "denied"
				cs.emit(v, b)
			}
			w.answers <- false
		}
		return nil
	}
	if err := v.folderGone(); err != nil {
		return err
	}
	cs.start(v, m, p)
	return nil
}

// folderGone says if the folder a chat works in isn't there anymore. Ollama's
// own is made if it isn't there yet.
func (v *view) folderGone() error {
	folder := cmp.Or(v.info.Folder, ownFolder())
	if folder == ownFolder() {
		return os.MkdirAll(folder, 0o755)
	}
	if !isFolder(folder) {
		return fmt.Errorf("%s isn't there anymore. Choose another folder", folder)
	}
	return nil
}

// start starts a turn on a message. The lock is held.
func (cs *chats) start(v *view, m message, p Prefs) {
	run, cancel := context.WithCancel(context.Background())
	t := &turn{
		cancel: cancel, done: make(chan struct{}), waiting: make(map[string]waiting),
		p: p, m: m,
	}
	v.turn = t
	v.writing, v.note = "", ""
	// A model may use a call's ID again in a later turn.
	clear(v.calls)
	history := slices.Clone(v.messages)
	cs.ask(v, m, p, history, v.whited)
	user := m.forModel()
	if len(v.news) > 0 {
		user.Content += "\n\n[" + strings.Join(v.news, " ") + "]"
		v.news = nil
	}
	go cs.run(run, v, t, v.info, user, slices.Clone(history))
}

// ask adds one of the person's messages to a chat. before is what the model
// saw before it. An edit before it can't be undone anymore, as the message
// would go too. The lock is held.
func (cs *chats) ask(v *view, m message, p Prefs, before []api.Message, whited bool) {
	v.past = nil
	c := &v.info
	c.Model, c.Effort = p.Model, p.Effort
	c.Folder = cmp.Or(c.Folder, ownFolder())
	if c.Title == "" {
		c.Title = cut(firstLine(m.text), 60)
		if c.Title == "" {
			c.Title = cut(attachedTitle(m.shown), 60)
		}
	}
	if c.First == "" {
		c.First = gist(cmp.Or(m.text, c.Title))
	}
	v.approvals.SetMode(mode(p.policy()))
	b := cs.add(v, Block{Kind: "user", Text: m.text, Files: m.shown})
	v.said = append(v.said, &said{block: b.ID, before: before, known: true, whited: whited})
	c.Status, c.Answer, c.Updated = "working", "", time.Now()
	cs.changed(v)
}

// take gives a working model the messages sent since it began, closing its
// reply so far. Ones for another model wait for the turn to end.
func (cs *chats) take(v *view, t *turn, messages []api.Message) []api.Message {
	taken := func() (taken []api.Message) {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if v.turn != t || t.stopped {
			return nil
		}
		for _, note := range v.heard {
			taken = append(taken, api.Message{Role: "user", Content: "[" + note + "]"})
		}
		v.heard = nil
		asked := false
		for len(v.queue) > 0 && v.queue[0].p.Model == v.info.Model && v.queue[0].p.Effort == v.info.Effort {
			q := v.queue[0]
			v.queue = v.queue[1:]
			if !asked {
				cs.finish(v)
				asked = true
			}
			cs.ask(v, q.m, q.p, append(slices.Clone(messages), taken...), false)
			taken = append(taken, q.m.forModel())
		}
		if len(taken) > 0 {
			t.answer.Reset()
			cs.queueChanged(v)
		}
		return taken
	}()
	for i := range taken {
		taken[i].Images = onWhite(taken[i].Images)
	}
	return taken
}

// queueChanged tells the page what waits for the model. The lock is held.
func (cs *chats) queueChanged(v *view) {
	cs.events.Emit("chat.queued", map[string]any{"id": v.info.ID, "queued": v.queuedUp()})
}

func (v *view) queuedUp() []Queued {
	list := []Queued{}
	for _, q := range v.queue {
		item := Queued{ID: q.id, Text: q.m.text}
		for _, f := range q.m.shown {
			item.Files = append(item.Files, outgoing{Attached: f})
		}
		list = append(list, item)
	}
	return list
}

// takeBack returns a message the model hasn't got to, or with no item, all
// of them, for the message box to have again.
func (cs *chats) takeBack(id, item string) []Queued {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return []Queued{}
	}
	var left []queued
	back := []Queued{}
	for _, q := range v.queue {
		if item != "" && q.id != item {
			left = append(left, q)
			continue
		}
		one := Queued{ID: q.id, Text: q.m.text}
		for _, f := range q.m.shown {
			o := outgoing{Attached: f}
			if f.Path == "" {
				o.Data = base64.StdEncoding.EncodeToString(f.data)
			}
			one.Files = append(one.Files, o)
		}
		back = append(back, one)
	}
	if v.queue = left; len(back) > 0 {
		cs.queueChanged(v)
	}
	return back
}

// halt stops a chat's turn, if one is going on, and waits for it to end.
func (cs *chats) halt(ctx context.Context, id string) error {
	cs.mu.Lock()
	var t *turn
	if v := cs.views[id]; v != nil {
		if t = v.turn; t != nil {
			v.queue = nil
			cs.queueChanged(v)
			t.stopped = true
			t.cancel()
		}
	}
	cs.mu.Unlock()
	if t == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	select {
	case <-t.done:
		return nil
	case <-ctx.Done():
		return errors.New("the reply didn't stop")
	}
}

// sentFiles are the files one of the person's messages came with.
func (cs *chats) sentFiles(id, block string) ([]Attached, error) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil {
		if b := v.block(block); b != nil && b.Kind == "user" {
			return slices.Clone(b.Files), nil
		}
	}
	return nil, errors.New("that message isn't there anymore")
}

// edit goes back to one of the person's messages, by its block, and has the
// chat carry on from there with m in its place. With restore, the files
// changed since are put back too.
func (cs *chats) edit(ctx context.Context, id, block string, m message, p Prefs, restore bool) (PutBack, error) {
	m.text = strings.TrimSpace(m.text)
	if m.text == "" && len(m.shown) == 0 {
		return PutBack{}, errors.New("the message is empty")
	}
	if err := cs.halt(ctx, id); err != nil {
		return PutBack{}, err
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return PutBack{}, fmt.Errorf("no chat %q", id)
	}
	if v.turn != nil {
		return PutBack{}, errWorking
	}
	at := slices.IndexFunc(v.said, func(s *said) bool { return s.block == block })
	from := slices.IndexFunc(v.blocks, func(b Block) bool { return b.ID == block })
	if at < 0 || from < 0 {
		return PutBack{}, errors.New("that message isn't there anymore")
	}
	if err := v.folderGone(); err != nil {
		return PutBack{}, err
	}
	old := &past{
		info: v.info, auto: v.auto, note: v.note, blocks: v.blocks, messages: v.messages, whited: v.whited, said: v.said, at: at,
	}
	var put PutBack
	if restore {
		var changes []*change
		for _, s := range v.said[at:] {
			changes = append(changes, s.changes...)
		}
		old.undone, put = putBack(changes, false)
	}
	s := v.said[at]
	if v.messages, v.whited = slices.Clone(s.before), s.whited; !s.known {
		v.messages, v.whited = earlier(toChat(v.info, v.blocks[:from]).Messages), false
	}
	v.blocks, v.said = slices.Clone(v.blocks[:from]), slices.Clone(v.said[:at])
	if at == 0 {
		v.info.First = ""
		if v.auto {
			v.info.Title = ""
		}
	}
	v.used, v.news, v.unsaved, v.past = 0, nil, true, nil
	cs.replaced(v)
	cs.start(v, m, p)
	old.block = v.blocks[from].ID
	v.past = old
	cs.changed(v)
	return put, nil
}

// unedit undoes the last edit: the chat is as it was before it, and so are
// the files.
func (cs *chats) unedit(ctx context.Context, id string) error {
	if err := cs.halt(ctx, id); err != nil {
		return err
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || v.past == nil || v.turn != nil {
		return errors.New("there's no edit to undo")
	}
	old := v.past
	var changes []*change
	for _, s := range v.said[min(old.at, len(v.said)):] {
		changes = append(changes, s.changes...)
	}
	putBack(changes, false)
	slices.Reverse(old.undone)
	putBack(old.undone, true)
	// A name the person gave since stays.
	if !v.auto && old.auto {
		old.info.Title, old.auto = v.info.Title, false
	}
	v.info, v.auto, v.note = old.info, old.auto, old.note
	if v.info.Status == "working" || v.info.Status == "waiting" {
		v.info.Status = "stopped"
	}
	v.blocks, v.messages, v.whited, v.said = old.blocks, old.messages, old.whited, old.said
	v.used, v.news, v.unsaved, v.past = 0, nil, true, nil
	for i := range v.blocks {
		if b := &v.blocks[i]; b.Kind == "end" {
			if s := v.saidBy(b.ID); s != nil {
				b.Changes = s.shown()
			}
		}
	}
	cs.replaced(v)
	cs.changed(v)
	cs.dirty(v)
	return nil
}

// setFolder changes the folder a chat works in, between its turns.
func (cs *chats) setFolder(id, folder string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	if v.turn != nil {
		return errWorking
	}
	if v.info.Folder != folder {
		v.info.Folder, v.worktree = folder, v.worktree && inRepo(folder)
		_, v.from = madeFrom(folder)
		cs.look(v)
		cs.changed(v)
		cs.dirty(v)
	}
	return nil
}

// setMode changes when tools ask in every chat, for the calls they make
// from now on.
func (cs *chats) setMode(policy string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	for _, v := range cs.views {
		v.approvals.SetMode(mode(policy))
	}
}

func mode(policy string) agent.ApprovalMode {
	if policy == "auto" {
		return agent.ApprovalModeAuto
	}
	return agent.ApprovalModeReview
}

// stop ends a chat's turn: calls waiting for the person won't run, and the
// model stops.
func (cs *chats) stop(id string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	if t := v.turn; t != nil {
		t.stopped = true
		t.cancel()
	}
	return nil
}

// approve answers a tool call waiting for the person, by its block. always
// allows calls like it in the chat from now on, such as the same command,
// and the ones waiting with it.
func (cs *chats) approve(id, block string, allow, always bool) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil || v.turn == nil {
		return errNothingWaiting
	}
	w, ok := v.turn.waiting[block]
	if !ok {
		return errNothingWaiting
	}
	always = allow && always && w.scope != ""
	if always {
		v.approvals.GrantScopes([]string{w.scope})
	}
	for id, other := range v.turn.waiting {
		if id != block && !(always && other.scope == w.scope) {
			continue
		}
		delete(v.turn.waiting, id)
		if b := v.block(id); b != nil {
			b.State = "running"
			if !allow {
				b.State = "denied"
			}
			cs.emit(v, b)
		}
		other.answers <- allow
	}
	return nil
}

// remove stops a chat's turn and commands, and forgets the chat, which it
// returns.
func (cs *chats) remove(id string) *view {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v != nil && v.turn != nil {
		v.turn.stopped = true
		v.turn.cancel()
		v.queue = nil
	}
	if v != nil {
		v.stopAll()
	}
	delete(cs.views, id)
	cs.events.Emit("chat.deleted", map[string]any{"id": id})
	return v
}

// restore brings back a chat that was removed, as it was.
func (cs *chats) restore(v *view) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v.turn != nil {
		v.turn, v.info.Status = nil, "stopped"
	}
	v.unsaved = true
	cs.views[v.info.ID] = v
	cs.changed(v)
	cs.dirty(v)
}

// close stops every turn and command, and waits a little for them to end.
func (cs *chats) close() {
	cs.mu.Lock()
	var done []chan struct{}
	for _, v := range cs.views {
		if t := v.turn; t != nil {
			t.stopped = true
			t.cancel()
			done = append(done, t.done)
		}
		done = append(done, v.stopAll()...)
	}
	cs.mu.Unlock()
	deadline := time.After(5 * time.Second)
	for _, d := range done {
		select {
		case <-d:
		case <-deadline:
			return
		}
	}
}

// run runs a turn to its end, and keeps what the model saw of it.
func (cs *chats) run(ctx context.Context, v *view, t *turn, c chat, user api.Message, history []api.Message) {
	cs.mu.Lock()
	whited := v.whited
	cs.mu.Unlock()
	user.Images = onWhite(user.Images)
	for i := range history {
		if !whited {
			history[i].Images = onWhite(history[i].Images)
		}
	}
	var result *agent.RunResult
	c, err := cs.branchOff(ctx, v, t, c)
	if err == nil {
		result, err = cs.agent(ctx, v, t, c, user, history)
	}
	if err == nil && result != nil && result.Status == agent.RunStatusDenied {
		err = errors.New("Auto review didn't allow a tool call, so the turn stopped")
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	defer close(t.done)
	if cs.views[c.ID] != v {
		return
	}
	if result != nil {
		v.messages, v.whited = result.Messages, true
	}
	t.cancel()
	if err != nil && !t.stopped && !t.failed && !errors.Is(err, context.Canceled) {
		t.failed = true
		cs.add(v, failure(err.Error(), c.Model))
	}
	v.turn = nil
	v.news, v.heard = append(v.news, v.heard...), nil
	v.info.Status = "done"
	switch {
	case t.stopped:
		v.info.Status = "stopped"
	case t.failed:
		v.info.Status = "failed"
	}
	v.info.Answer = strings.TrimSpace(t.answer.String())
	v.info.Updated = time.Now()
	cs.end(v, t)
	cs.changed(v)
	// What was sent too late for the model to get to, or for another model,
	// is next.
	if len(v.queue) > 0 {
		q := v.queue[0]
		v.queue = v.queue[1:]
		cs.queueChanged(v)
		cs.start(v, q.m, q.p)
	}
}

// agent runs the agent on a turn's message.
func (cs *chats) agent(ctx context.Context, v *view, t *turn, c chat, user api.Message, history []api.Message) (*agent.RunResult, error) {
	// A model that takes a while to load says so.
	loading := time.AfterFunc(time.Second, func() {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if v.turn == t {
			v.note = "Loading " + catalog.Label(c.Model)
			cs.changed(v)
		}
	})
	s, opts, reviewer, err := cs.session(ctx, c, keeper{cs, v, t})
	loading.Stop()
	if err != nil {
		return nil, err
	}
	cs.mu.Lock()
	v.window, v.note = s.Compactor.ContextWindowTokens(nil), ""
	v.weigh(s, opts)
	if v.turn == t {
		cs.changed(v)
	}
	cs.mu.Unlock()
	s.Interject = func(messages []api.Message) []api.Message { return cs.take(v, t, messages) }
	s.ApprovalState = &v.approvals
	s.ApprovalPrompter = agent.AutoReviewPrompter{
		State:    &v.approvals,
		Reviewer: &agent.AutoReviewer{Client: cs.client, Model: reviewer},
		Next:     asker{cs: cs, v: v, t: t},
	}
	s.ApprovalPrompter = reviewed{next: s.ApprovalPrompter, cs: cs, v: v, t: t}
	s.EventSinks = []agent.EventSink{agent.EventSinkFunc(func(e agent.Event) error {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if v.turn == t && cs.views[c.ID] == v {
			cs.event(v, t, e)
		}
		return nil
	})}
	opts.Messages, opts.NewMessages = history, []api.Message{user}
	return s.Run(ctx, opts)
}

// session sets the agent up for a chat's model as ollama run does: its
// tools and skills if the model can use them, how much of the conversation
// it can see, and the model Auto review asks.
func (cs *chats) session(ctx context.Context, c chat, k keeper) (*agent.Session, agent.RunOptions, string, error) {
	name := agent.ModelID(c.Model)
	cloud := catalog.IsCloud(c.Model) || modelref.HasExplicitCloudSource(name)
	if !cloud {
		// Loading the model first tells how much it can see.
		if err := cs.client.Chat(ctx, &api.ChatRequest{Model: name}, func(api.ChatResponse) error { return nil }); err != nil {
			return nil, agent.RunOptions{}, "", err
		}
	}
	show, err := cs.client.Show(ctx, &api.ShowRequest{Model: name})
	if err != nil {
		return nil, agent.RunOptions{}, "", err
	}
	window, allocated := cs.window(ctx, show, name, cloud)
	reviewer := agent.DefaultReviewer(name, cloud, allocated)
	online := cs.web != nil && cs.web()
	if modelref.HasExplicitCloudSource(reviewer) && !online {
		reviewer = ""
	}
	sees := slices.Contains(show.Capabilities, "vision")
	var client agent.ChatClient = cs.client
	if !sees {
		client = blind{client}
	}
	s := &agent.Session{
		Client:         client,
		WorkingDir:     c.Folder,
		SupportsImages: sees,
		Compactor:      &agent.SimpleCompactor{Client: client, Options: agent.CompactionOptions{ContextWindowTokens: window}},
	}
	opts := agent.RunOptions{ChatID: c.ID, Model: name, Think: think(c.Effort)}
	system := strings.TrimSpace(show.System + "\n\n" + cs.instructions() + aboutWorktree(c.Folder))
	if !agent.SupportsTasks(show.Capabilities) {
		s.DisableTools = true
		opts.SystemPrompt = system
		return s, opts, reviewer, nil
	}
	s.Tools = &agent.Registry{}
	for _, tool := range []agent.Tool{&tools.Read{}, &editTool{keeper: k}, &writeTool{keeper: k}, &commandTool{Bash: tools.Bash{Timeout: -1}, cs: cs, v: k.v}} {
		s.Tools.Register(tool)
	}
	if online {
		s.Tools.Register(&tools.WebSearch{Client: cs.client})
		s.Tools.Register(&eachFetch{tools.WebFetch{Client: cs.client}})
	}
	if skills, _ := agent.LoadDefaultSkills(c.Folder); skills != nil && len(skills.List()) > 0 {
		s.Skills = skills
		s.Tools.Register(&tools.Skill{Catalog: skills})
	}
	opts.SystemPrompt = agent.TaskPrompt(system, c.Folder, s.Tools, s.Skills, window)
	return s, opts, reviewer, nil
}

// blind leaves images out of what a model that can't see is sent, such as
// the ones in a chat from before, and says where they were. The chat keeps
// them, for a model that can.
type blind struct{ agent.ChatClient }

func (b blind) Chat(ctx context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	r := *req
	r.Messages = slices.Clone(req.Messages)
	for i := range r.Messages {
		if len(r.Messages[i].Images) > 0 {
			r.Messages[i].Images = nil
			r.Messages[i].Content += "\n[The user attached an image here, which you can't see.]"
		}
	}
	return b.ChatClient.Chat(ctx, &r, fn)
}

// window is how much of the conversation a model sees: what the server
// loaded it with, or else what it was trained with. allocated is what the
// server loaded a local model with, if it says.
func (cs *chats) window(ctx context.Context, show *api.ShowResponse, name string, cloud bool) (window, allocated int) {
	n := cmp.Or(show.ServingContextLength, show.Details.ContextLength)
	if n == 0 {
		arch, _ := show.ModelInfo["general.architecture"].(string)
		if f, ok := show.ModelInfo[arch+".context_length"].(float64); ok {
			n = int(f)
		}
	}
	if cloud {
		return n, 0
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	if ps, err := cs.client.ListRunning(ctx); err == nil {
		if a := agent.Allocation(name, ps.Models, time.Now()); a > 0 {
			return a, a
		}
	}
	return cmp.Or(n, 8192), 0
}

// instructions tell the model where it is.
func (cs *chats) instructions() string {
	return "You're in the Ollama app on the user's computer. Ollama asks the user before tool calls that change anything.\n" + cs.about()
}

// about tells the model the day, who the person is, and how to write.
func (cs *chats) about() string {
	var b strings.Builder
	fmt.Fprintf(&b, "Today is %s.", time.Now().Format("Monday, January 2, 2006"))
	if cs.person != "" {
		b.WriteString(" The user's name is " + cs.person + ".")
	}
	b.WriteString("\nAnswer in short, plain sentences. Use numbered lists for steps and bullets for items. Use **bold** for key numbers. Do not use tables.")
	return b.String()
}

// think is the think value for an effort: off, on, or one of the model's
// levels. Empty leaves the model's default.
func think(effort string) *api.ThinkValue {
	switch effort {
	case "":
		return nil
	case "off":
		return &api.ThinkValue{Value: false}
	case "on":
		return &api.ThinkValue{Value: true}
	}
	return &api.ThinkValue{Value: effort}
}

// event shows what the agent did. The lock is held.
func (cs *chats) event(v *view, t *turn, e agent.Event) {
	switch p := e.Payload.(type) {
	case *agent.MessageDelta:
		t.answer.WriteString(p.Content)
		cs.write(v, "text", p.Content)
	case *agent.ThinkingDelta:
		cs.write(v, "thinking", p.Thinking)
	case *agent.ToolOutput:
		cs.output(v, v.calls[p.ToolCallID], p.Content)
	case *agent.ToolStarted:
		t.answer.Reset()
		cs.tool(v, p.ToolCallID, p.ToolName, p.Args, "running", nil, "")
		v.note = doing(p.ToolName, p.Args)
		cs.changed(v)
	case *agent.ToolFinished:
		b := v.block(v.calls[p.ToolCallID])
		if b == nil {
			b = cs.tool(v, p.ToolCallID, p.ToolName, p.Args, "", nil, "")
		}
		if v.away(b.ID) {
			// It shows as it runs on, until it ends.
			break
		}
		j := v.jobs[b.ID]
		delete(v.jobs, b.ID)
		b.State = map[agent.ToolStatus]string{
			agent.ToolStatusDone:    "done",
			agent.ToolStatusDenied:  "denied",
			agent.ToolStatusSkipped: "skipped",
		}[p.ToolStatus]
		if b.State == "" {
			b.State = "failed"
		}
		if j != nil && j.stopped {
			b.State = "stopped"
		}
		b.Output, b.Patch = clip(plain(p.Content)), ""
		if p.ToolName == "edit" && b.State == "done" {
			// The edit tool says what it changed, then the diff.
			if summary, diff, ok := strings.Cut(p.Content, "\n"); ok && strings.HasPrefix(diff, "--- ") {
				b.Output, b.Patch = summary, diff
			}
		}
		cs.emit(v, b)
		cs.look(v)
	case *agent.MetricsEvent:
		if m := p.Metrics; m != nil {
			v.used = m.PromptEvalCount + m.EvalCount
			if m.EvalDuration > 0 {
				v.speed = float64(m.EvalCount) / m.EvalDuration.Seconds()
			}
			cs.changed(v)
		}
	case *agent.CompactionStarted:
		v.writing = ""
		t.notice = cs.add(v, Block{Kind: "notice", State: "running", Text: "Summarizing earlier messages to make room"}).ID
		v.note = "Summarizing earlier messages"
		cs.changed(v)
	case *agent.Compacted:
		cs.noticed(v, t, "done", "Summarized earlier messages to make room", p.Content)
		v.used = p.AfterTokens
		cs.changed(v)
	case *agent.CompactionSkipped:
		cs.noticed(v, t, "failed", "Couldn't summarize earlier messages", p.Content)
	case *agent.ModelRetry:
		v.note = "Trying again"
		cs.changed(v)
	case *agent.RunError:
		t.failed = true
		v.writing = ""
		cs.add(v, failure(p.Error, v.info.Model))
	}
}

// noticed ends the notice that the conversation is being summarized. The
// lock is held.
func (cs *chats) noticed(v *view, t *turn, state, text, detail string) {
	b := v.block(t.notice)
	t.notice = ""
	if b == nil {
		b = cs.add(v, Block{Kind: "notice"})
	}
	b.State, b.Text, b.Output = state, text, detail
	cs.emit(v, b)
	v.note = ""
}

var escapes = regexp.MustCompile(`\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]`)

// plain is a command's output as a terminal would leave it: without colors,
// and with each line as it was last drawn, as a progress bar draws over
// itself.
func plain(s string) string {
	if !strings.ContainsAny(s, "\x1b\r") {
		return s
	}
	lines := strings.Split(escapes.ReplaceAllString(strings.ReplaceAll(s, "\r\n", "\n"), ""), "\n")
	for i, line := range lines {
		line = strings.TrimRight(line, "\r")
		lines[i] = line[strings.LastIndexByte(line, '\r')+1:]
	}
	return strings.Join(lines, "\n")
}

// failure is an error block for what went wrong, in the cloud's own words
// when it's something the person can do something about.
func failure(text, model string) Block {
	b := Block{Kind: "error", Text: text}
	if p := catalog.ProblemOf(text); p != nil {
		n := p.Notice(catalog.Label(model))
		b.Text = strings.TrimSpace(n.Title + ". " + n.Detail)
		b.Problem = &Problem{Kind: p.Kind, Notice: n}
	}
	return b
}

// asker asks the person about the calls the agent wants to make, on the
// page, and waits for their answers. A call they don't allow doesn't run,
// nor do the others it came with, and the model hears so and carries on.
// Calls they always allow don't ask again in the chat.
type asker struct {
	cs *chats
	v  *view
	t  *turn
}

func (a asker) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	cs, v, t := a.cs, a.v, a.t
	answers := make(chan bool, len(req.Calls))
	var blocks []string
	cs.mu.Lock()
	if v.turn != t {
		cs.mu.Unlock()
		return agent.Approval{}, context.Canceled
	}
	for _, call := range req.Calls {
		b := cs.tool(v, call.ToolCallID, call.ToolName, call.Args, "waiting", review(req.DeniedReview), alwaysLabel(call))
		t.waiting[b.ID] = waiting{answers: answers, scope: call.ApprovalScope}
		blocks = append(blocks, b.ID)
	}
	if len(req.Calls) > 0 {
		v.note = asking(req.Calls[0].ToolName, req.Calls[0].Args)
	}
	v.info.Status = "waiting"
	cs.changed(v)
	cs.notify(v, "Wants to "+lower(v.note))
	cs.mu.Unlock()

	allow := true
	for range blocks {
		select {
		case allow = <-answers:
		case <-ctx.Done():
			return agent.Approval{}, ctx.Err()
		}
		if !allow {
			break
		}
	}

	cs.mu.Lock()
	defer cs.mu.Unlock()
	for _, id := range blocks {
		delete(t.waiting, id)
	}
	if v.turn == t {
		v.info.Status = "working"
		cs.changed(v)
	}
	if !allow {
		reason := "The user declined this tool call."
		if r := req.DeniedReview; r != nil && r.Rationale != "" {
			reason += " " + r.Rationale
		}
		return agent.Approval{Decision: agent.DenyAndContinue, Reason: reason}, nil
	}
	return agent.Approval{Decision: agent.ApproveOnce}, nil
}

// reviewed shows what Auto review said on the calls it graded.
type reviewed struct {
	next agent.ApprovalPrompter
	cs   *chats
	v    *view
	t    *turn
}

func (r reviewed) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	a, err := r.next.PromptApproval(ctx, req)
	if err != nil || a.Review == nil {
		return a, err
	}
	r.cs.mu.Lock()
	defer r.cs.mu.Unlock()
	if r.v.turn != r.t {
		return a, nil
	}
	state := "running"
	if !a.Allowed() {
		state = "denied"
	}
	for _, call := range req.Calls {
		r.cs.tool(r.v, call.ToolCallID, call.ToolName, call.Args, state, review(a.Review), "")
	}
	return a, nil
}

func review(d *agent.ReviewDecision) *Review {
	if d == nil {
		return nil
	}
	return &Review{Model: d.Model, Outcome: d.Outcome, Risk: d.Risk, Rationale: d.Rationale}
}

// attachedNote tells the model where a message's files are, so it can read
// them as it needs.
func attachedNote(paths []string) string {
	if len(paths) == 0 {
		return ""
	}
	return "\n\n<attached_files>\nThe user attached these files:\n" + strings.Join(paths, "\n") + "\n</attached_files>"
}

// attachedTitle names a message of only files, by their names.
func attachedTitle(files []Attached) string {
	names := make([]string, len(files))
	for i, f := range files {
		names[i] = f.Name
	}
	return strings.Join(names, ", ")
}
