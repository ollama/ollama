//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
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
	// changes are the files the reply going on changed.
	changes []*change
	// queue are messages sent while the chat worked, which the model hasn't
	// got to.
	queue []queued
	// news is what the model hasn't heard yet, and hears at its next step, or
	// with the next message.
	news []news
	// used is how much of the model's window the conversation takes, in
	// tokens, or 0 if that isn't known, and system and tools how much of it
	// Ollama's instructions and tools do.
	used, window, system, tools int
	// refused is why the person's account last couldn't use the web.
	refused string
	// outputs are what commands printed that was too long for the model,
	// which can read more of it.
	outputs tools.ShellOutputs
}

// said is one of the person's messages: what the model saw before it, so the
// chat can go back to it, and the news it heard with it.
type said struct {
	block string
	// before is nil and known false in a chat from history, where the
	// blocks say what there is to say.
	before        []api.Message
	known, whited bool
	news          []news
}

// news is how a command that ran in the background ended, by its block.
type news struct {
	block, text string
}

// inWords is news as the model hears it.
func inWords(all []news) string {
	var texts []string
	for _, n := range all {
		texts = append(texts, n.text)
	}
	return "[" + strings.Join(texts, " ") + "]"
}

// turn is one message and everything the agent does after it.
type turn struct {
	cancel context.CancelFunc
	done   chan struct{}
	// message is its message's block.
	message string
	// p are the prefs it runs with. What's turned off before it's ready, with its
	// tools, goes.
	p     Prefs
	ready bool
	// waiting are the tool calls waiting for the person, by their blocks.
	waiting map[string]waiting
	// answer is what the model wrote since its last tool call.
	answer  strings.Builder
	failed  bool
	stopped bool
	// refused is why Auto review didn't allow a call, once it hasn't, and
	// blocked is the tool it was for.
	refused, blocked string
	// notice is the block saying the conversation is being summarized, and
	// asked says that's all the turn is for.
	notice string
	asked  bool
	// tools and skills are those the model has, for the folder the chat works in.
	// leave ends the run that has them, once the chat moves to another.
	tools  *agent.Registry
	skills *agent.SkillCatalog
	leave  context.CancelFunc
	// downloading says it waits for its model to download, and sees that its
	// model sees images.
	downloading, sees bool
}

func (t *turn) has(tool string) bool {
	if t.tools == nil {
		return false
	}
	_, ok := t.tools.Get(tool)
	return ok
}

// waiting is a tool call waiting for an answer. scope is what always
// allowing it covers, or empty if it can only be allowed once.
type waiting struct {
	answers chan bool
	scope   string
}

// message is what the person sent.
type message struct {
	text  string
	files []Attached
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

// errUnseen is a message with images for a model that can't see them.
var errUnseen = errors.New("the model can't see images")

var (
	errNothingWaiting = errors.New("nothing is waiting for approval")
	errGone           = errors.New("that message is gone")
)

// create starts a chat with no messages yet. It can wait for a model to
// be picked before its first message.
func (cs *chats) create(p Prefs, incognito bool) (Summary, error) {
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
	if m.text == "" && len(m.files) == 0 {
		return errors.New("the message is empty")
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	p = cs.latest(p)
	if t := v.turn; t != nil {
		v.next++
		v.queue = append(v.queue, queued{id: "q" + strconv.Itoa(v.next), m: m, p: p})
		cs.queueChanged(v)
		v.moveOn()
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
	if p.Agent {
		if err := v.folderGone(); err != nil {
			return err
		}
	}
	cs.start(v, m, p)
	return nil
}

// moveOn gives up on a model that's downloading once there's a message for
// another. The lock is held.
func (v *view) moveOn() {
	t := v.turn
	if t.downloading && slices.ContainsFunc(v.queue, func(q queued) bool { return q.p.Model != t.p.Model }) {
		t.stopped = true
		t.cancel()
	}
}

// folderGone says if the folder a chat works in isn't there anymore. Ollama's
// own is made if it isn't there yet.
func (v *view) folderGone() error {
	folder := cmp.Or(v.info.Folder, ownFolder())
	if folder == ownFolder() {
		return os.MkdirAll(folder, 0o755)
	}
	if !isFolder(folder) {
		return fmt.Errorf("couldn't find %s. Choose another folder", folder)
	}
	return nil
}

// newTurn gives a chat a turn to run. The lock is held.
func (v *view) newTurn(p Prefs) (context.Context, *turn) {
	ctx, cancel := context.WithCancel(context.Background())
	v.turn = &turn{cancel: cancel, done: make(chan struct{}), waiting: make(map[string]waiting), p: p}
	return ctx, v.turn
}

// start starts a turn on a message. The lock is held.
func (cs *chats) start(v *view, m message, p Prefs) {
	history := slices.Clone(v.messages)
	b := cs.ask(v, m, p, history, v.whited)
	b.missed = true
	ctx, t := v.newTurn(p)
	t.message = b.ID
	v.writing, v.note = nil, ""
	// A model may use a call's ID again in a later turn.
	clear(v.calls)
	cs.changed(v)
	go cs.run(ctx, v, t, v.info, m, slices.Clone(history))
}

// ask adds one of the person's messages to a chat, and returns its block. before
// is what the model saw before it. The lock is held.
func (cs *chats) ask(v *view, m message, p Prefs, before []api.Message, whited bool) *Block {
	c := &v.info
	c.Model, c.Effort = p.Model, p.Effort
	c.Folder = cmp.Or(c.Folder, ownFolder())
	if c.Title == "" {
		v.naming = v.needsName()
		c.Title = cut(firstLine(m.text), 60)
		if c.Title == "" {
			c.Title = cut(attachedTitle(m.files), 60)
		}
	}
	if c.First == "" {
		c.First = gist(cmp.Or(m.text, c.Title))
	}
	c.Archived = false
	// Keep the model even if the app quits before its first reply.
	b := cs.add(v, Block{Kind: "user", Text: m.text, Files: m.files, Model: p.Model, effort: p.Effort, told: p.Agent})
	v.said = append(v.said, &said{block: b.ID, before: before, known: true, whited: whited})
	c.Status, c.Answer, c.Updated = "working", "", time.Now()
	cs.changed(v)
	return b
}

// take gives a working model the messages sent since it began, closing its
// reply so far. Ones for another model, with other tools, or that name a skill,
// wait for the turn to end.
func (cs *chats) take(v *view, t *turn, messages []api.Message) []api.Message {
	taken := func() (taken []api.Message) {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if v.turn != t || t.stopped {
			return nil
		}
		if len(v.news) > 0 {
			taken = append(taken, api.Message{Role: "user", Content: inWords(v.news)})
			last := v.said[len(v.said)-1]
			last.news, v.news = append(last.news, v.news...), nil
		}
		fits := func(q queued) bool {
			same := q.p.Model == v.info.Model && q.p.Effort == v.info.Effort && q.p.Agent == t.p.Agent && q.p.WebSearch == t.p.WebSearch
			sees := t.sees || !slices.ContainsFunc(q.m.files, func(f Attached) bool { return isImage(f.data) })
			return same && sees && skillIn(t.skills, q.m.text) == ""
		}
		asked := false
		for len(v.queue) > 0 && fits(v.queue[0]) {
			q := v.queue[0]
			v.queue = v.queue[1:]
			if !asked {
				cs.finish(v)
				asked = true
			}
			cs.ask(v, q.m, q.p, append(slices.Clone(messages), taken...), false)
			taken = append(taken, forModel(q.m.text, q.m.files, q.p.Agent))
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
	cs.dirty(v)
}

func (v *view) queuedUp() []Queued {
	list := []Queued{}
	for _, q := range v.queue {
		item := Queued{ID: q.id, Text: q.m.text}
		for _, f := range q.m.files {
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
		for _, f := range q.m.files {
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

// halt stops what a chat has done since one of its blocks: its turn, and then the
// commands that went on in the background. It waits for them to end.
func (cs *chats) halt(ctx context.Context, v *view, block string) error {
	cs.mu.Lock()
	t := v.turn
	if t != nil {
		v.queue = nil
		cs.queueChanged(v)
		t.stopped = true
		t.cancel()
	}
	cs.mu.Unlock()
	if t != nil {
		if err := await(ctx, t.done); err != nil {
			return err
		}
	}
	cs.mu.Lock()
	var commands []chan struct{}
	if from := v.at(block); from >= 0 {
		commands = v.stopCommands(v.blocks[from:])
	}
	cs.mu.Unlock()
	return await(ctx, commands...)
}

// await waits for what was stopped to end.
func await(ctx context.Context, done ...chan struct{}) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	for _, d := range done {
		select {
		case <-d:
		case <-ctx.Done():
			return errors.New("couldn't stop the reply")
		}
	}
	return nil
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
	return nil, errGone
}

// edit goes back to one of the person's messages, by its block, and has the
// chat carry on from there with m in its place, once all it replaces has ended.
// Files stay as they are.
func (cs *chats) edit(ctx context.Context, id, block string, m message, p Prefs) error {
	m.text = strings.TrimSpace(m.text)
	if m.text == "" && len(m.files) == 0 {
		return errors.New("the message is empty")
	}
	cs.mu.Lock()
	v := cs.views[id]
	var err error
	switch {
	case v == nil || v.block(block) == nil:
		err = errGone
	case p.Agent:
		err = v.folderGone()
	}
	cs.mu.Unlock()
	if err != nil {
		return err
	}
	if err := cs.halt(ctx, v, block); err != nil {
		return err
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v.turn != nil {
		return errWorking
	}
	at, from := slices.IndexFunc(v.said, func(s *said) bool { return s.block == block }), v.at(block)
	if at < 0 || from < 0 || cs.views[id] != v {
		return errGone
	}
	s := v.said[at]
	if v.messages, v.whited = slices.Clone(s.before), s.whited; !s.known {
		v.messages, v.whited = earlier(toChat(v.info, v.blocks[:from]).Messages), false
	}
	// What it heard since of a command from before, it hasn't now.
	var again []news
	for _, s := range v.said[at:] {
		again = append(again, s.news...)
	}
	v.blocks, v.said = slices.Clone(v.blocks[:from]), slices.Clone(v.said[:at])
	v.news = slices.DeleteFunc(append(again, v.news...), func(n news) bool { return v.block(n.block) == nil })
	if at == 0 {
		v.info.First = ""
		if v.auto {
			v.info.Title, v.titled = "", false
		}
	}
	v.used = 0
	cs.replaced(v)
	cs.start(v, m, cs.latest(p))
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
	cs.move(v, folder)
	return nil
}

// move has a chat work in a folder. The lock is held.
func (cs *chats) move(v *view, folder string) {
	if v.info.Folder == folder {
		return
	}
	v.info.Folder, v.worktree = folder, v.worktree && inRepo(folder)
	_, v.from = madeFrom(folder)
	cs.look(v)
	cs.changed(v)
	cs.save(v, false)
}

// setMode changes how this chat reviews subsequent calls, including those
// in a running turn. A call already waiting for the person still waits.
func (cs *chats) setMode(id, choice string) error {
	if choice != "ask" && choice != "auto" {
		return errors.New("choose Ask or Auto")
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	v.setMode(mode(choice))
	cs.changed(v)
	cs.save(v, false)
	return nil
}

func (v *view) setMode(m agent.ApprovalMode) {
	v.info.Mode = m
	v.approvals.SetMode(m)
}

// setPrefs keeps messages the model hasn't got to from using tools that
// have since been turned off.
func (cs *chats) setPrefs(p Prefs) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.prefs = p
	for _, v := range cs.views {
		for i := range v.queue {
			v.queue[i].p = cs.latest(v.queue[i].p)
		}
		if t := v.turn; t != nil && !t.ready {
			t.p = cs.latest(t.p)
		}
	}
}

// latest is a message's prefs without what's been turned off since. The lock is held.
func (cs *chats) latest(p Prefs) Prefs {
	p.Agent, p.WebSearch = p.Agent && cs.prefs.Agent, p.WebSearch && cs.prefs.WebSearch
	return p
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
	}
	if v != nil {
		v.stopCommands(v.blocks)
		v.outputs.Clear()
	}
	delete(cs.views, id)
	cs.stir()
	cs.events.Emit("chat.deleted", map[string]any{"id": id})
	return v
}

func (cs *chats) rememberDeleted(v *view) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.deleted[v.info.ID] = v
}

// takeDeleted lets either Undo or the end of its offer claim a deletion.
func (cs *chats) takeDeleted(id string) *view {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.deleted[id]
	delete(cs.deleted, id)
	return v
}

// restore brings back a chat that was removed, as it was, once the reply that
// removing it stopped has ended.
func (cs *chats) restore(ctx context.Context, v *view) error {
	cs.mu.Lock()
	t := v.turn
	cs.mu.Unlock()
	if t != nil {
		if err := await(ctx, t.done); err != nil {
			return err
		}
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.views[v.info.ID] = v
	if t != nil {
		v.turn, v.info.Status = nil, "stopped"
		cs.end(v)
	}
	cs.changed(v)
	cs.dirty(v)
	return nil
}

// close stops every turn and command, and waits a little for them to end.
func (cs *chats) close() {
	cs.mu.Lock()
	var done []chan struct{}
	for _, v := range cs.views {
		defer v.outputs.Close()
		// What's waiting its turn mustn't start now.
		v.queue = nil
		if t := v.turn; t != nil {
			t.stopped = true
			t.cancel()
			done = append(done, t.done)
		}
		done = append(done, v.stopCommands(v.blocks)...)
	}
	cs.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	await(ctx, done...)
}

// run runs a turn to its end, and keeps what the model saw of it.
func (cs *chats) run(ctx context.Context, v *view, t *turn, c chat, m message, history []api.Message) {
	cs.mu.Lock()
	whited := v.whited
	cs.mu.Unlock()
	for i := range history {
		if !whited {
			history[i].Images = onWhite(history[i].Images)
		}
	}
	var result *agent.RunResult
	c, err := cs.branchOff(ctx, v, t, c)
	if err == nil {
		result, err = cs.agent(ctx, v, t, c, m, history)
	}
	refused := err == nil && result != nil && result.Status == agent.RunStatusDenied
	cs.mu.Lock()
	defer cs.mu.Unlock()
	defer close(t.done)
	if b := v.block(t.message); result == nil || b.missed {
		// The model never got it, or the news with it.
		last := v.said[len(v.said)-1]
		v.news, last.news = append(last.news, v.news...), nil
	} else {
		v.messages, v.whited = result.Messages, true
		if v.stats != nil && !t.stopped {
			v.stats.Reason = result.Latest.DoneReason
		}
	}
	t.cancel()
	if cs.views[c.ID] != v {
		return
	}
	if err != nil && !t.stopped && !t.failed && !errors.Is(err, context.Canceled) {
		t.failed = true
		b := failure(err.Error(), c.Model)
		switch {
		case errors.As(err, new(downloadError)):
			b = problem("missing", c.Model, catalog.Notice{Title: "Couldn't download " + modelName(c.Model), Detail: err.Error()})
		case errors.Is(err, errUnseen):
			b = problem("images", c.Model, catalog.Notice{Title: modelName(c.Model) + " can't see images"})
		}
		cs.add(v, b)
	}
	if refused && !t.stopped {
		t.failed = true
		cs.add(v, refusal(t.blocked, t.refused))
	}
	if result != nil && !t.stopped && !t.failed {
		full := result.Latest.DoneReason == "length"
		if silent(v.blocks) {
			t.failed = true
			cs.add(v, unanswered(c.Model, full))
		} else if full {
			cs.add(v, Block{Kind: "notice", State: "done", Text: "The reply was cut off. Ask it to continue."})
		}
	}
	v.turn = nil
	v.info.Status = "done"
	switch {
	case t.stopped:
		v.info.Status = "stopped"
	case t.failed:
		v.info.Status = "failed"
	}
	v.info.Answer = strings.TrimSpace(t.answer.String())
	v.info.Updated = time.Now()
	cs.end(v)
	cs.changed(v)
	cs.goOn(v)
}

// goOn starts on what was sent too late for the model to get to, or that had to
// wait for the turn to end. The lock is held.
func (cs *chats) goOn(v *view) {
	if len(v.queue) == 0 {
		return
	}
	q := v.queue[0]
	v.queue = v.queue[1:]
	cs.queueChanged(v)
	cs.start(v, q.m, q.p)
}

// noneKept says all of a chat was summarized, its last message too, as nothing
// was going on in it.
const noneKept = -1

// compact summarizes a chat because the person asked, as happens by itself once
// it fills the model's window.
func (cs *chats) compact(id string, p Prefs) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	switch {
	case v == nil:
		return fmt.Errorf("no chat %q", id)
	case v.turn != nil:
		return errWorking
	case len(v.messages) == 0:
		return errors.New("nothing to summarize yet")
	}
	ctx, t := v.newTurn(p)
	t.asked = true
	was := v.info.Status
	v.info.Model, v.info.Effort, v.info.Status = p.Model, p.Effort, "working"
	cs.event(v, t, agent.Event{Payload: &agent.CompactionStarted{}})
	go func(c chat, messages []api.Message) {
		result, err := cs.summarize(ctx, v, t, c, messages)
		cs.mu.Lock()
		defer cs.mu.Unlock()
		defer close(t.done)
		t.cancel()
		if cs.views[c.ID] != v {
			return
		}
		switch {
		case t.stopped:
			cs.noticed(v, t, "skipped", "Stopped summarizing", "")
		case err != nil:
			cs.noticed(v, t, "failed", "Couldn't summarize earlier messages", err.Error())
		case !result.Compacted:
			cs.noticed(v, t, "skipped", "Nothing to summarize yet", "")
		default:
			v.messages = result.Messages
			result.KeptTurns = noneKept
			cs.event(v, t, agent.Event{Payload: &agent.Compacted{Content: result.Summary, CompactionStats: result.CompactionStats}})
		}
		v.turn, v.info.Status = nil, was
		cs.changed(v)
		cs.goOn(v)
	}(v.info, slices.Clone(v.messages))
	return nil
}

// summarize has a chat's model summarize it.
func (cs *chats) summarize(ctx context.Context, v *view, t *turn, c chat, messages []api.Message) (agent.CompactionResult, error) {
	s, opts, err := cs.session(ctx, c, keeper{cs, v, t})
	if err != nil {
		return agent.CompactionResult{}, err
	}
	keep := 0
	return s.Compactor.MaybeCompact(ctx, agent.CompactionRequest{
		ChatID: c.ID, Model: opts.Model, Messages: messages, Think: opts.Think,
		Force: true, KeepUserTurns: &keep, Budget: s.PromptBudget(opts),
	})
}

// nameAfter is how long to wait before trying to name a chat mid-turn.
const nameAfter = 4 * time.Second

// nameEarly retries on long turns while the chat still needs a name. A local
// model is busy answering, so it names the chat when the turn ends.
func (cs *chats) nameEarly(v *view, t *turn) {
	cs.mu.Lock()
	early := v.turn == t && !t.stopped && !t.downloading && v.needsName()
	id, cloud := v.info.ID, catalog.IsCloud(v.info.Model)
	cs.mu.Unlock()
	switch {
	case !early:
	case cloud && cs.ended != nil:
		cs.ended(id)
	default:
		cs.named(id)
	}
}

// awaitOllama waits a little for Ollama, which may still be starting, with the
// app or for a changed setting.
func awaitOllama(ctx context.Context, client *api.Client) {
	for deadline := time.Now().Add(5 * time.Second); client.Heartbeat(ctx) != nil && ctx.Err() == nil && time.Now().Before(deadline); {
		time.Sleep(200 * time.Millisecond)
	}
}

// agent runs the agent on a turn's message. When the model moves the chat to another
// folder, it's set up again, as that folder has instructions and skills of its own.
func (cs *chats) agent(ctx context.Context, v *view, t *turn, c chat, m message, history []api.Message) (*agent.RunResult, error) {
	early := time.AfterFunc(nameAfter, func() { cs.nameEarly(v, t) })
	defer early.Stop()
	awaitOllama(ctx, cs.client)
	// A model that takes a while to load says so.
	loading := time.AfterFunc(time.Second, func() {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if v.turn == t && !t.downloading {
			v.note = "Loading " + modelName(c.Model)
			cs.changed(v)
		}
	})
	s, opts, err := cs.session(ctx, c, keeper{cs, v, t})
	loading.Stop()
	if err != nil {
		return nil, err
	}
	// It's ready, so agent mode is on or off for good.
	user := forModel(m.text, m.files, t.p.Agent)
	if len(user.Images) > 0 && !s.SupportsImages {
		return nil, errUnseen
	}
	user.Images = onWhite(user.Images)
	cs.mu.Lock()
	v.block(t.message).told = t.p.Agent
	if len(v.news) > 0 {
		user.Content = strings.TrimSpace(user.Content + "\n\n" + inWords(v.news))
		v.said[len(v.said)-1].news, v.news = v.news, nil
	}
	cs.mu.Unlock()
	opts.Messages, opts.NewMessages, opts.SkillName = history, []api.Message{user}, skillIn(s.Skills, m.text)
	for {
		result, err := cs.work(ctx, v, t, s, opts)
		cs.mu.Lock()
		moved := v.info.Folder != c.Folder
		c = v.info
		cs.mu.Unlock()
		if !moved || ctx.Err() != nil {
			return result, err
		}
		// What this turn is about begins where it did, unless it's been summarized.
		at := min(len(opts.Messages), len(result.Messages)-1)
		for at > 0 && result.Messages[at].Role != "user" {
			at--
		}
		if s, opts, err = cs.setUp(ctx, c, keeper{cs, v, t}); err != nil {
			return result, err
		}
		opts.Messages, opts.NewMessages = result.Messages[:at], result.Messages[at:]
	}
}

// work runs the agent until it's done, or the chat moves to another folder.
func (cs *chats) work(ctx context.Context, v *view, t *turn, s *agent.Session, opts agent.RunOptions) (*agent.RunResult, error) {
	ctx, leave := context.WithCancel(ctx)
	defer leave()
	cs.mu.Lock()
	t.tools, t.skills, t.sees, t.leave = s.Tools, s.Skills, s.SupportsImages, leave
	v.window, v.note = s.Compactor.ContextWindowTokens(nil), ""
	v.weigh(s, opts)
	if v.turn == t {
		cs.changed(v)
	}
	cs.mu.Unlock()
	s.Interject = func(messages []api.Message) []api.Message { return cs.take(v, t, messages) }
	s.ReportRequest = func(context.Context, api.ChatRequest) error {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if b := v.block(t.message); b.missed {
			b.missed = false
			cs.dirty(v)
		}
		return nil
	}
	s.EventSinks = []agent.EventSink{agent.EventSinkFunc(func(e agent.Event) error {
		cs.mu.Lock()
		defer cs.mu.Unlock()
		switch e.Payload.(type) {
		case *agent.CompactionStarted, *agent.CompactionSkipped:
			// It tries to summarize as it stops too, which can't work.
			if ctx.Err() != nil && t.notice == "" {
				return nil
			}
		}
		if v.turn == t && cs.views[v.info.ID] == v {
			cs.event(v, t, e)
		}
		return nil
	})}
	return s.Run(ctx, opts)
}

// session loads a chat's model, which tells how much it can see, and sets the
// agent up for it. One that isn't here downloads first.
func (cs *chats) session(ctx context.Context, c chat, k keeper) (*agent.Session, agent.RunOptions, error) {
	// Use the API name from the picker. The agent's cloud/ shorthand
	// would redirect a local model in a namespace literally named cloud.
	cloud := catalog.IsCloud(c.Model)
	if cloud && cs.signedOut() {
		return nil, agent.RunOptions{}, errors.New("unauthorized")
	}
	if !cloud {
		cs.mu.Lock()
		p := k.t.p
		p.WebSearch = p.WebSearch && !k.v.noWeb
		cs.mu.Unlock()
		load := func() error { return agent.LoadModel(ctx, cs.client, c.Model, nil, cs.usesTools(p)) }
		err := load()
		if notHere(err) {
			k.downloading(true, "")
			// A pull uses the installed name. Retry the original request
			// with its source constraint intact.
			if err = cs.fetch(ctx, strings.TrimSuffix(c.Model, ":local")); err == nil {
				k.downloading(false, "Loading "+modelName(c.Model))
				err = load()
			}
		}
		if err != nil {
			return nil, agent.RunOptions{}, err
		}
	}
	return cs.setUp(ctx, c, k)
}

// usesTools says chats with these prefs give their model tools, if it supports them.
func (cs *chats) usesTools(p Prefs) bool {
	return p.Agent || p.WebSearch && cs.web != nil && cs.web()
}

// notHere says an error is Ollama's for a model that isn't here.
func notHere(err error) bool {
	var status api.StatusError
	return errors.As(err, &status) && status.StatusCode == http.StatusNotFound
}

// downloading says a turn waits for its model to download, or has it, and what
// it does then.
func (k keeper) downloading(on bool, note string) {
	k.cs.mu.Lock()
	defer k.cs.mu.Unlock()
	if k.v.turn != k.t {
		return
	}
	// It names the chat once it's here.
	k.t.downloading, k.v.note, k.v.naming = on, note, false
	k.v.moveOn()
	k.cs.changed(k.v)
}

// setUp sets the agent up for a chat's model as ollama run does: its
// tools and skills if the model can use them, how much of the conversation
// it can see, and the model Auto review asks. Files, commands and skills
// come only in agent mode, and web search only when it's on.
func (cs *chats) setUp(ctx context.Context, c chat, k keeper) (*agent.Session, agent.RunOptions, error) {
	name := c.Model
	cloud := catalog.IsCloud(name)
	show, err := cs.client.Show(ctx, &api.ShowRequest{Model: name})
	if err != nil {
		return nil, agent.RunOptions{}, err
	}
	window, allocated := cs.window(ctx, show, name, cloud)
	reviewer := agent.DefaultReviewer(name, cloud, allocated, show)
	if reviewer != "" && modelref.HasExplicitLocalSource(name) {
		reviewer = name
	}
	online := cs.web != nil && cs.web()
	if modelref.HasExplicitCloudSource(reviewer) && (!online || cs.signedOut()) {
		reviewer = ""
	}
	sees := slices.Contains(show.Capabilities, "vision")
	s := &agent.Session{
		Client:           recalls{cs.client},
		WorkingDir:       c.Folder,
		SupportsImages:   sees,
		Compactor:        &agent.SimpleCompactor{Client: cs.client, Options: agent.CompactionOptions{ContextWindowTokens: window}},
		ApprovalState:    &k.v.approvals,
		ApprovalPrompter: reviewed{reviewer: agent.AutoReviewer{Client: cs.client, Model: reviewer}, cs: cs, v: k.v, t: k.t},
	}
	opts := agent.RunOptions{ChatID: c.ID, Model: name, SystemPrompt: show.System}
	usesTools := agent.SupportsTasks(show.Capabilities)
	cs.mu.Lock()
	k.t.ready = true
	p := k.t.p
	web := p.WebSearch && online && !k.v.noWeb
	cs.mu.Unlock()
	opts.Think = think(offered(show).choice(c.Effort, p.thinkEnabled))
	if !usesTools || (!p.Agent && !web) {
		s.DisableTools = true
		return s, opts, nil
	}
	s.Tools = &agent.Registry{}
	if p.Agent {
		for _, tool := range []agent.Tool{&tools.Read{Outputs: &k.v.outputs}, &editTool{keeper: k}, &writeTool{keeper: k}, &commandTool{Bash: tools.Bash{Outputs: &k.v.outputs, Timeout: -1}, cs: cs, v: k.v}, &openFolder{cs, k.v, k.t}} {
			s.Tools.Register(tool)
		}
	}
	if web {
		s.Tools.Register(&search{tools.WebSearch{Client: cs.client}, k})
		if fetch := (tools.WebFetch{Client: cs.client}); p.Agent {
			s.Tools.Register(&eachFetch{fetch, k})
		} else {
			s.Tools.Register(&seenFetch{fetch, k})
		}
	}
	if !p.Agent {
		return s, opts, nil
	}
	if skills, _ := agent.LoadDefaultSkills(c.Folder); skills != nil && len(skills.List()) > 0 {
		s.Skills = skills
		s.Tools.Register(&tools.Skill{Catalog: skills})
	}
	opts.SystemPrompt = agent.TaskPrompt(show.System, c.Folder, s.Tools, s.Skills, window)
	return s, opts, nil
}

// recalls tells a model in words what it did with tools it doesn't have now, as
// after Agent mode is turned off. Seeing its calls, it would make more.
type recalls struct{ agent.ChatClient }

func (c recalls) Chat(ctx context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	told := *req
	told.Messages = recalled(req.Messages, req.Tools)
	err := c.ChatClient.Chat(ctx, &told, fn)
	if err != nil && lasting(err.Error()) {
		// Without its status, the agent doesn't try again.
		return errors.New(err.Error())
	}
	return err
}

// lasting says trying again doesn't help with an error, such as one for a plan
// that's needed.
func lasting(text string) bool {
	p := catalog.ProblemOf(text)
	return p != nil && (p.Kind == "plan" || p.Kind == "billing" || p.Kind == "memory" || p.Kind == "limit" && (p.Reason != "" || p.Upgrade))
}

// recalled is a conversation with only calls to these tools in it. What came of
// the others goes with the message that led to them.
func recalled(messages []api.Message, tools api.Tools) []api.Message {
	have := func(name string) bool {
		return name == agent.CompactionToolName || slices.ContainsFunc(tools, func(t api.Tool) bool { return t.Function.Name == name })
	}
	var out []api.Message
	asked := -1
	calls := map[string]api.ToolCallFunction{}
	joins := false
	for _, m := range messages {
		switch {
		case m.Role == "user":
			asked, joins = len(out), false
		case m.Role == "tool" && !have(m.ToolName):
			if asked < 0 {
				asked, out = len(out), append(out, api.Message{Role: "user"})
			}
			call := calls[m.ToolCallID]
			q := &out[asked]
			q.Content = strings.TrimSpace(fmt.Sprintf("%s\n\n[Then you used %s %s, and got:\n%s]", q.Content, m.ToolName, call.Arguments.String(), m.Content))
			q.Images = append(slices.Clone(q.Images), m.Images...)
			continue
		case m.Role == "assistant":
			kept := slices.DeleteFunc(slices.Clone(m.ToolCalls), func(c api.ToolCall) bool {
				calls[c.ID] = c.Function
				return !have(c.Function.Name)
			})
			lost := len(kept) < len(m.ToolCalls)
			if lost {
				m.ToolCalls, m.Thinking = kept, ""
			}
			if joins {
				last := &out[len(out)-1]
				m.Content = strings.TrimSpace(last.Content + "\n\n" + m.Content)
				out = out[:len(out)-1]
			}
			joins = lost && len(kept) == 0
			if joins && m.Content == "" {
				joins = false
				continue
			}
		}
		out = append(out, m)
	}
	return out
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
		if !t.has(p.ToolName) {
			break
		}
		t.answer.Reset()
		cs.tool(v, p.ToolCallID, p.ToolName, p.Args, "running", nil, "")
		v.note = doing(p.ToolName, p.Args)
		cs.changed(v)
	case *agent.ToolFinished:
		// One the model made up did nothing.
		if !t.has(p.ToolName) {
			break
		}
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
		if t.stopped && b.State == "running" {
			// It ends with the turn, and keeps what it printed.
			if j != nil {
				b.Output = printed(j.output)
			}
			break
		}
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
		b.Output, b.Patch = printed(p.Content), ""
		if b.State == "failed" && strings.HasSuffix(p.Content, webDown) {
			b.Output, b.Problem = "Error: "+v.refused, webProblem(v.refused)
		}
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
			if v.stats == nil {
				v.stats = &Stats{}
			}
			v.stats.add(m)
			cs.changed(v)
		}
	case *agent.CompactionStarted:
		v.writing = nil
		t.notice = cs.add(v, Block{Kind: "notice", State: "running", Text: "Summarizing earlier messages", Model: v.info.Model}).ID
		v.note = "Summarizing earlier messages"
		cs.changed(v)
	case *agent.Compacted:
		if b := v.block(t.notice); b != nil {
			b.kept = &p.KeptTurns
		}
		cs.noticed(v, t, "done", "Summarized earlier messages", p.Content)
		v.used = p.AfterTokens
		cs.changed(v)
	case *agent.CompactionSkipped:
		cs.noticed(v, t, "failed", "Couldn't summarize earlier messages", p.Content)
	case *agent.ModelRetry:
		v.note = "Trying again"
		cs.changed(v)
	case *agent.RunError:
		t.failed = true
		v.writing = nil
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

// notes are what the agent tells the model about a command's output, around
// it: where all of it is, and that it was stopped.
var notes = regexp.MustCompile(`^\[[^\n]* (?:saved to [^\n]*|log unavailable)\]\n(?:\[read start=[^\n]*\]\n)?|\s*\[The user stopped this command\.\]$`)

// printed keeps the full result without terminal controls or notes to the model.
func printed(s string) string {
	return plain(notes.ReplaceAllString(s, ""))
}

// statusLine is an HTTP status before what went wrong.
var statusLine = regexp.MustCompile(`^[45]\d\d [A-Z][A-Za-z' -]*: `)

// failure is an error block for what went wrong, in plain words when it's
// something the person can do something about.
func failure(text, model string) Block {
	if p := catalog.ProblemOf(text); p != nil {
		return problem(p.Kind, model, p.Notice(modelName(model)))
	}
	return Block{Kind: "error", Text: statusLine.ReplaceAllString(text, "")}
}

func problem(kind, model string, n catalog.Notice) Block {
	return Block{Kind: "error", Text: strings.TrimSpace(n.Title + ". " + n.Detail), Problem: &Problem{Kind: kind, Model: model, Notice: n}}
}

// silent says the model wrote nothing since the person's last message.
func silent(blocks []Block) bool {
	for _, b := range slices.Backward(blocks) {
		switch {
		case b.Kind == "user":
			return true
		case b.Kind == "text" && strings.TrimSpace(b.Text) != "":
			return false
		}
	}
	return true
}

// unanswered is a reply with nothing in it. full says it's because thinking
// took all the room there was.
func unanswered(model string, full bool) Block {
	n := catalog.Notice{Title: modelName(model) + " didn't answer"}
	if full {
		n.Detail = "It ran out of room while thinking. Try a new chat or a bigger context window."
	}
	return problem("stopped", model, n)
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

// reviewed has Auto review grade calls, or the person, and shows what it said.
type reviewed struct {
	reviewer agent.AutoReviewer
	cs       *chats
	v        *view
	t        *turn
}

// EffectiveMode is Ask when nothing can review for Auto, as the page shows.
func (r reviewed) EffectiveMode(context.Context) agent.ApprovalMode {
	return r.v.approvals.EffectiveMode(r.reviewer.Model != "")
}

func (r reviewed) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	r.reviewer.OutputFiles = r.v.outputs.Referenced(req.Calls)
	a, err := agent.AutoReviewPrompter{
		State:    &r.v.approvals,
		Reviewer: &r.reviewer,
		Next:     asker{cs: r.cs, v: r.v, t: r.t},
	}.PromptApproval(ctx, req)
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
		r.t.refused, r.t.blocked = a.Review.Rationale, req.Calls[0].ToolName
	}
	for _, call := range req.Calls {
		r.cs.tool(r.v, call.ToolCallID, call.ToolName, call.Args, state, review(a.Review), "")
	}
	return a, nil
}

// refusal says Auto review stopped the turn, at which tool, and why.
func refusal(tool, why string) Block {
	what := "a command"
	switch tool {
	case "web_fetch":
		what = "a web page"
	case "write", "edit":
		what = "a change"
	}
	return problem("review", "", catalog.Notice{Title: "Auto review stopped " + what, Detail: cmp.Or(why, "You didn't ask for it.")})
}

func review(d *agent.ReviewDecision) *Review {
	if d == nil {
		return nil
	}
	return &Review{Model: d.Model, Outcome: d.Outcome, Risk: d.Risk, Rationale: d.Rationale}
}

// attachedTitle names a message of only files, by their names.
func attachedTitle(files []Attached) string {
	names := make([]string, len(files))
	for i, f := range files {
		names[i] = f.Name
	}
	return strings.Join(names, ", ")
}
