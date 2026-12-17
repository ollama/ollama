//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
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

// conversation is what the model sees of a chat, and the turn going on.
type conversation struct {
	messages  []api.Message
	turn      *turn
	approvals agent.ApprovalState
}

// turn is one message and everything the agent does after it.
type turn struct {
	cancel context.CancelFunc
	done   chan struct{}
	// waiting are the tool calls waiting for the person, by their blocks.
	waiting map[string]waiting
	// answer is what the model wrote since its last tool call.
	answer  strings.Builder
	failed  bool
	stopped bool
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

var errNothingWaiting = errors.New("nothing is waiting for approval")

// create starts a chat with no messages yet.
func (cs *chats) create(p Prefs, incognito bool) (Summary, error) {
	if strings.TrimSpace(p.Model) == "" {
		return Summary{}, errors.New("choose a model")
	}
	now := time.Now()
	v := &view{
		info:      chat{ID: uuid.NewString(), Folder: p.Folder, Model: p.Model, Effort: p.Effort, Created: now, Updated: now},
		calls:     make(map[string]string),
		incognito: incognito,
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cs.views[v.info.ID] = v
	cs.changed(v)
	return v.summary(), nil
}

// send has a chat work on a message, with the prefs as they are now. A
// message sent while the chat works or waits takes over: the turn stops,
// what waits is declined, and the message is what's next.
func (cs *chats) send(ctx context.Context, id string, m message, p Prefs) error {
	m.text = strings.TrimSpace(m.text)
	if m.text == "" && len(m.shown) == 0 {
		return errors.New("the message is empty")
	}
	cs.mu.Lock()
	var t *turn
	if v := cs.views[id]; v != nil {
		t = v.turn
	}
	cs.mu.Unlock()
	if t != nil {
		cs.stop(id)
		ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		select {
		case <-t.done:
		case <-ctx.Done():
			return errors.New("the reply didn't stop")
		}
	}

	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	switch {
	case v == nil:
		return fmt.Errorf("no chat %q", id)
	case v.turn != nil:
		return errors.New("wait for the reply, or stop it")
	}
	c := &v.info
	c.Model, c.Effort = p.Model, p.Effort
	c.Folder = cmp.Or(c.Folder, p.Folder)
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

	run, cancel := context.WithCancel(context.Background())
	t = &turn{cancel: cancel, done: make(chan struct{}), waiting: make(map[string]waiting)}
	v.turn = t
	v.writing, v.note = "", ""
	// A model may use a call's ID again in a later turn.
	clear(v.calls)
	cs.add(v, Block{Kind: "user", Text: m.text, Files: m.shown})
	c.Status, c.Answer, c.Updated = "working", "", time.Now()
	cs.changed(v)

	user := api.Message{Role: "user", Content: strings.TrimSpace(m.text + m.files + attachedNote(m.paths)), Images: m.images}
	go cs.run(run, v, t, *c, user, slices.Clone(v.messages))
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

// remove stops a chat's turn and forgets the chat.
func (cs *chats) remove(id string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil && v.turn != nil {
		v.turn.stopped = true
		v.turn.cancel()
	}
	delete(cs.views, id)
	cs.events.Emit("chat.deleted", map[string]any{"id": id})
}

// close stops every turn, and waits a little for them to end.
func (cs *chats) close() {
	cs.mu.Lock()
	var done []chan struct{}
	for _, v := range cs.views {
		if t := v.turn; t != nil {
			t.stopped = true
			t.cancel()
			done = append(done, t.done)
		}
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
	result, err := cs.agent(ctx, v, t, c, user, history)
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
		v.messages = result.Messages
	}
	t.cancel()
	if err != nil && !t.stopped && !t.failed && !errors.Is(err, context.Canceled) {
		t.failed = true
		cs.add(v, failure(err.Error(), c.Model))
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
}

// agent runs the agent on a turn's message.
func (cs *chats) agent(ctx context.Context, v *view, t *turn, c chat, user api.Message, history []api.Message) (*agent.RunResult, error) {
	s, opts, reviewer, err := cs.session(ctx, c)
	if err != nil {
		return nil, err
	}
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
func (cs *chats) session(ctx context.Context, c chat) (*agent.Session, agent.RunOptions, string, error) {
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
	system := strings.TrimSpace(show.System + "\n\n" + cs.instructions())
	if !agent.SupportsTasks(show.Capabilities) {
		s.DisableTools = true
		opts.SystemPrompt = system
		return s, opts, reviewer, nil
	}
	s.Tools = &agent.Registry{}
	var read agent.Tool = &tools.Read{}
	if holdsHome(c.Folder) {
		read = &homeRead{}
	}
	for _, tool := range []agent.Tool{read, &tools.Edit{}, &tools.Write{}, &tools.Bash{}} {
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
	var b strings.Builder
	b.WriteString("You're in the Ollama app on the user's computer. Ollama asks the user before tool calls that change anything.\n")
	fmt.Fprintf(&b, "Today is %s.", time.Now().Format("Monday, January 2, 2006"))
	if cs.about != "" {
		b.WriteString(" " + cs.about)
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
		b.State = map[agent.ToolStatus]string{
			agent.ToolStatusDone:    "done",
			agent.ToolStatusDenied:  "denied",
			agent.ToolStatusSkipped: "skipped",
		}[p.ToolStatus]
		if b.State == "" {
			b.State = "failed"
		}
		b.Output, b.Patch = clip(p.Content), ""
		if p.ToolName == "edit" && b.State == "done" {
			// The edit tool says what it changed, then the diff.
			if summary, diff, ok := strings.Cut(p.Content, "\n"); ok && strings.HasPrefix(diff, "--- ") {
				b.Output, b.Patch = summary, diff
			}
		}
		cs.emit(v, b)
	case *agent.RunError:
		t.failed = true
		v.writing = ""
		cs.add(v, failure(p.Error, v.info.Model))
	}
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
		b := cs.tool(v, call.ToolCallID, call.ToolName, call.Args, "waiting", review(req.DeniedReview), alwaysLabel(call, v.info.Folder))
		t.waiting[b.ID] = waiting{answers: answers, scope: call.ApprovalScope}
		blocks = append(blocks, b.ID)
	}
	if len(req.Calls) > 0 {
		v.note = asking(req.Calls[0].ToolName, req.Calls[0].Args)
	}
	v.info.Status = "waiting"
	cs.changed(v)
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
