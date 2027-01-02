package cmd

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/types/model"
)

func TestTaskApprovalsLastOnlyForCurrentChat(t *testing.T) {
	session := taskSession{dir: t.TempDir(), info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	const scope = "bash\x00/project\x00go test"
	first, _ := session.core()
	first.ApprovalState.GrantScopes([]string{scope})
	second, _ := session.core()
	if !second.ApprovalState.Allows(scope) || second.ApprovalState.Allows(scope+" ./...") {
		t.Fatal("expected only the exact command to be remembered between turns")
	}
	session.setMode("full")
	session.core()
	session.setMode("ask")
	ask, _ := session.core()
	if ask.ApprovalState.AllGranted() {
		t.Fatal("full access survived changing to ask")
	}
	if _, err := executeTask(t.Context(), &session, "/clear"); err != nil {
		t.Fatal(err)
	}
	cleared, _ := session.core()
	if cleared.ApprovalState.Allows(scope) {
		t.Fatal("clear kept the command grant")
	}
}

func TestTaskShellOutputAcrossTurns(t *testing.T) {
	dir := t.TempDir()
	padding := strings.Repeat("padding\n", 800)
	if err := os.WriteFile(filepath.Join(dir, "build.log"), []byte(padding+"missing assertion\n"+padding+"FAIL\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	shell := (&tools.Bash{}).Name()
	logPath := func(preview string) string {
		_, rest, _ := strings.Cut(preview, "saved to ")
		path, _, _ := strings.Cut(rest, "\n")
		return strings.TrimSuffix(path, "]")
	}
	reviews := make(chan api.ChatRequest, 4)
	previews := make(chan string, 2)
	info := &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/show" {
			json.NewEncoder(w).Encode(info)
			return
		}
		var req api.ChatRequest
		if r.URL.Path != "/api/chat" || json.NewDecoder(r.Body).Decode(&req) != nil || len(req.Messages) == 0 {
			t.Errorf("unexpected request to %s", r.URL.Path)
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		last := req.Messages[len(req.Messages)-1]
		reply := api.Message{Role: "assistant"}
		switch {
		case req.Model == "reviewer":
			reviews <- req
			reply.Content = `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"inspect the build"}`
		case last.Role == "tool":
			if last.ToolName == shell && strings.Contains(last.Content, "saved to ") {
				previews <- last.Content
			}
			reply.Content = "done"
		default:
			args := api.NewToolCallFunctionArguments()
			name := shell
			var path string
			for _, m := range req.Messages {
				if m.Role == "tool" && m.ToolName == shell {
					path = logPath(m.Content)
				}
			}
			switch last.Content {
			case "inspect build":
				args.Set("command", "cat build.log")
			case "search log":
				if shell == "powershell" {
					args.Set("command", `Select-String 'missing' -LiteralPath "`+path+`"`)
				} else {
					args.Set("command", `grep -n missing "`+path+`"`)
				}
			default:
				name = "read"
				args.Set("path", path)
				args.Set("start", 801)
				args.Set("end", 801)
			}
			reply.ToolCalls = []api.ToolCall{{Function: api.ToolCallFunction{Name: name, Arguments: args}}}
		}
		json.NewEncoder(w).Encode(api.ChatResponse{Message: reply, Done: true})
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{
		dir: dir, client: api.NewClient(base, server.Client()), info: info, window: 8192,
		opts: runOptions{Model: "writer"}, override: "reviewer", cloudEnabled: true,
	}
	defer s.outputs.Close()
	s.setMode("auto")
	for _, reset := range []string{"/clear", "/load log"} {
		if _, err := executeTask(t.Context(), &s, "inspect build"); err != nil {
			t.Fatal(err)
		}
		if len(previews) != 1 {
			t.Fatal("expected the log path in the request following the shell command")
		}
		preview := <-previews
		path := logPath(preview)
		if path == "" || !strings.Contains(preview, "FAIL") || strings.Contains(preview, "missing assertion") {
			t.Fatalf("expected a path and final failure in a truncated preview: %.300s", preview)
		}
		hints := []string{"1602 lines", "bytes", "start=", "end="}
		if shell == "powershell" {
			hints = append(hints, "Get-Content", "Select-String")
		} else {
			hints = append(hints, "sed -n", "grep -n")
		}
		for _, hint := range hints {
			if !strings.Contains(preview, hint) {
				t.Fatalf("missing %q in 8K model request: %.320s", hint, preview)
			}
		}
		s.override = "" // No human prompter or eligible reviewer for this read.
		if _, err := executeTask(t.Context(), &s, "show line 801"); err != nil {
			t.Fatal(err)
		}
		messages := s.conversation.prompt
		if got := messages[len(messages)-2].Content; strings.TrimSpace(got) != "missing assertion" {
			t.Fatalf("unexpected log selection: %.300s", got)
		}
		if len(reviews) != 1 {
			t.Fatalf("expected only the initial command to be reviewed, got %d", len(reviews))
		}
		s.override = "reviewer"
		if _, err := executeTask(t.Context(), &s, "search log"); err != nil {
			t.Fatal(err)
		}
		if len(reviews) != 2 {
			t.Fatalf("expected both shell commands to be reviewed, got %d", len(reviews))
		}
		<-reviews
		review := <-reviews
		encoded, _ := json.Marshal(path)
		if !strings.Contains(review.Messages[0].Content, string(encoded)) || strings.Contains(review.Messages[0].Content, "missing assertion") {
			t.Fatalf("reviewer should get the log path without log contents: %s", review.Messages[0].Content)
		}
		if reset == "/load log" {
			if _, err := executeTask(t.Context(), &s, "/save log"); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := executeTask(t.Context(), &s, reset); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("%s kept the log: %v", reset, err)
		}
	}
}

func TestTaskWebRequiresDaemonSignIn(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "false")
	t.Setenv("OLLAMA_API_KEY", "fixture-key")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/status":
			json.NewEncoder(w).Encode(api.StatusResponse{})
		case "/api/me":
			http.Error(w, "signed out", http.StatusUnauthorized)
		default:
			t.Errorf("unexpected request to %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}, web: true}
	_, err := executeTask(t.Context(), &s, "/web on")
	if err == nil || !strings.Contains(err.Error(), "ollama signin") || s.web {
		t.Fatalf("/web on while signed out: web = %v, error = %v", s.web, err)
	}
}

func TestTaskSaveJSON(t *testing.T) {
	dir := t.TempDir()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("JSON export contacted %s", r.URL.Path)
		http.NotFound(w, r)
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{
		client: api.NewClient(base, server.Client()), dir: dir,
		info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
		opts: runOptions{Model: "writer", System: "Use Go.", Options: map[string]any{"temperature": 0.3}},
	}
	s.conversation.load([]api.Message{
		{Role: "user", Content: "Describe this", Images: []api.ImageData{{1, 2, 3}}},
		{Role: "assistant", Thinking: "PRIVATE-THINKING", Content: "An image."},
	})
	preview, err := executeTask(t.Context(), &s, "/prompt")
	if err != nil {
		t.Fatal(err)
	}
	want, err := json.MarshalIndent(preview.Action.(chatui.Preview).Request, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ command, filename string }{
		{"/save", "chat.json"},
		{"/save notes", "notes.json"},
		{"/save project.v1", "project.v1.json"},
		{"/save log.json", "log.json"},
		{"/save trace.json.json", "trace.json"},
	} {
		reply, err := executeTask(t.Context(), &s, tc.command)
		if err != nil || reply.Text != "Saved "+tc.filename {
			t.Fatalf("%s: %q, %v", tc.command, reply.Text, err)
		}
		data, err := os.ReadFile(filepath.Join(dir, tc.filename))
		if err != nil || strings.TrimSpace(string(data)) != string(want) {
			t.Fatalf("%s differs from /prompt: %v\n%s", tc.filename, err, data)
		}
	}
	path := filepath.Join(dir, "chat.json")
	if info, err := os.Stat(path); err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0o077 != 0 {
		t.Fatalf("expected a private file: %v, %v", info, err)
	}
	s.opts.HideThinking = true
	if _, err := executeTask(t.Context(), &s, "/save chat.json"); err == nil {
		t.Fatal("overwrote existing file")
	}
	if got, err := os.ReadFile(path); err != nil || strings.TrimSpace(string(got)) != string(want) {
		t.Fatal("failed save changed existing file")
	}
	if _, err := executeTask(t.Context(), &s, "/save private.JSON"); err != nil {
		t.Fatal(err)
	}
	private, err := os.ReadFile(filepath.Join(dir, "private.JSON"))
	if err != nil || strings.Contains(string(private), "PRIVATE-THINKING") || s.conversation.prompt[1].Thinking != "PRIVATE-THINKING" {
		t.Fatalf("suppressed thinking leaked or history changed: %v", err)
	}
	for _, name := range []string{"../outside", "nested/file.json", `..\outside.json`, ".", "..", ".json", ".json.json", "extra arg", filepath.Join(dir, "absolute.json")} {
		if _, err := executeTask(t.Context(), &s, "/save "+name); err == nil {
			t.Errorf("accepted %q", name)
		}
	}
	if runtime.GOOS != "windows" {
		target := filepath.Join(t.TempDir(), "outside.json")
		if err := os.Symlink(target, filepath.Join(dir, "link.json")); err != nil {
			t.Fatal(err)
		}
		if _, err := executeTask(t.Context(), &s, "/save link.json"); err == nil {
			t.Fatal("saved through a symlink")
		}
		if _, err := os.Stat(target); !os.IsNotExist(err) {
			t.Fatal("created a file outside the project")
		}
	}
}

func TestTaskLoadJSON(t *testing.T) {
	dir := t.TempDir()
	requests := make(chan api.ChatRequest, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			t.Errorf("unexpected request to %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		requests <- req
		json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "ok"}})
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{
		dir: dir, client: api.NewClient(base, server.Client()), systemOff: true, override: "checker",
		info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
		opts: runOptions{Model: "current", MultiModal: true, System: "Current instructions", Options: map[string]any{"temperature": 0.2}},
	}
	s.setMode("auto")
	s.conversation.load([]api.Message{{Role: "user", Content: "replace me"}})
	const saved = `{"model":"other:cloud","options":{"temperature":0.9},"think":true,"messages":[
		{"role":"system","content":"old instructions"},
		{"role":"user","content":"look","images":["AQID"]},
		{"role":"assistant","tool_calls":[{"id":"1","function":{"name":"read","arguments":{"path":"file"}}}]},
		{"role":"tool","tool_name":"read","tool_call_id":"1","content":"result"},
		{"role":"assistant","content":"answer","thinking":"thought"}]}`
	for _, name := range []string{"chat.json", "notes.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(saved), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, cmd := range []string{"/load notes", "/load notes.json", "/load notes.json.json", "/load"} {
		s.approvals.GrantScopes([]string{"previous chat"})
		reply, err := executeTask(t.Context(), &s, cmd)
		if err != nil {
			t.Fatal(err)
		}
		loaded, ok := reply.Action.(chatui.Load)
		if !ok || len(loaded) != 4 || loaded[0].Content != "look" || loaded[3].Content != "answer" {
			t.Fatalf("%s: %+v", cmd, reply.Result)
		}
		if s.approvals.Mode() != agent.ApprovalModeAuto || s.reviewer() != "checker" || s.approvals.Allows("previous chat") {
			t.Fatalf("%s changed mode or reviewer, or kept a previous chat grant", cmd)
		}
	}
	if len(requests) != 0 {
		t.Fatal("loading a chat sent a model request")
	}
	if _, err := executeTask(t.Context(), &s, "continue"); err != nil {
		t.Fatal(err)
	}
	req := <-requests
	msg := req.Messages
	if req.Model != "current" || req.Think != nil || req.Options["temperature"] != 0.2 ||
		len(msg) != 6 || msg[0].Content != "Current instructions" || msg[1].Content != "look" || len(msg[1].Images) != 1 ||
		len(msg[2].ToolCalls) != 1 || msg[2].ToolCalls[0].ID != "1" || msg[3].ToolCallID != "1" || msg[3].Content != "result" ||
		msg[4].Thinking != "thought" || msg[5].Content != "continue" {
		t.Fatalf("unexpected request after /load: %+v", req)
	}
}

func TestTaskLoadFailureKeepsConversation(t *testing.T) {
	dir := t.TempDir()
	s := taskSession{dir: dir, info: &api.ShowResponse{}, opts: runOptions{Model: "active"}}
	s.conversation.load([]api.Message{{Role: "user", Content: "keep me"}})
	s.approvals.GrantScopes([]string{"grant"})
	for name, data := range map[string]string{
		"broken": "{", "empty": `{"messages":[]}`, "system": `{"messages":[{"role":"system","content":"replace"}]}`,
		"invalid": `{"messages":[{"role":"user","content":"hi"},{"role":"unknown"}]}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name+".json"), []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "folder.json"), 0o700); err != nil {
		t.Fatal(err)
	}
	names := []string{"broken", "empty", "system", "invalid", "missing", "folder", ".json", "extra arg", "../outside", "nested/file", `..\outside`}
	if runtime.GOOS != "windows" {
		target := filepath.Join(t.TempDir(), "outside.json")
		if err := os.WriteFile(target, []byte(`{"messages":[{"role":"user","content":"outside"}]}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, filepath.Join(dir, "link.json")); err != nil {
			t.Fatal(err)
		}
		names = append(names, "link", target)
	}
	for _, name := range names {
		reply, err := executeTask(t.Context(), &s, "/load "+name)
		if err == nil || reply.Action != nil || len(s.conversation.prompt) != 1 || s.conversation.prompt[0].Content != "keep me" || !s.approvals.Allows("grant") {
			t.Fatalf("failed /load %s: %+v, %v", name, reply.Result, err)
		}
	}
}

func TestTaskModelSwitchSaveAndClear(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	t.Setenv("OLLAMA_SKILLS", filepath.Join(dir, "skills"))
	info := api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}, Messages: []api.Message{{Role: "user", Content: "original"}}}
	prompts := make(chan api.ChatRequest, 5)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{})
		case "/api/show":
			json.NewEncoder(w).Encode(info)
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			prompts <- req
			json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "ok"}})
		default:
			t.Errorf("unexpected request to %s", r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	session := taskSession{client: api.NewClient(base, server.Client()), dir: dir, cloudEnabled: true}
	ctx := context.Background()
	session.setMode("auto")
	session.selectModel(ctx, "local-chat", &info, true)
	execute := func(text string) chatui.Reply {
		t.Helper()
		reply, err := executeTask(ctx, &session, text)
		if err != nil {
			t.Fatal(err)
		}
		return reply
	}
	longRequest := strings.Repeat("Describe this part of the package. ", 80) + "Thanks."
	execute(longRequest)
	req := <-prompts
	if len(req.Messages) != 3 || req.Messages[1].Content != "original" {
		t.Fatal("the CLI should send stored messages exactly once")
	}
	switched := execute("/model writer:cloud")
	state := switched.State
	if !strings.Contains(switched.Text, "conversation") || state.Reviewer != agent.DefaultCloudReviewer {
		t.Fatalf("cloud switch = %+v", switched)
	}
	if text := execute("/show privacy").Text; !strings.Contains(text, "conversation") || !strings.Contains(text, "proposed actions") || strings.Contains(text, "URLs") {
		t.Fatalf("cloud disclosure = %q", text)
	}
	execute("continue")
	req = <-prompts
	if len(req.Messages) != 5 || req.Messages[1].Content != "original" || req.Messages[2].Content != longRequest {
		t.Fatal("lost prior turns on cloud switch")
	}
	if strings.Contains(req.Messages[0].Content, dir) {
		t.Fatal("cloud system prompt includes the absolute working directory")
	}
	state = execute("/reviewer model independent").State
	if state.Reviewer != "independent" {
		t.Errorf("override %s", state.Reviewer)
	}
	execute("/model writer")
	if text := execute("/show privacy").Text; strings.Contains(text, "proposed actions") || strings.Contains(text, "conversation") {
		t.Fatalf("stale cloud disclosure = %q", text)
	}
	if session.reviewer() != "independent" {
		t.Error("reviewer did not survive switch")
	}
	reset := execute("/reviewer default")
	if session.reviewer() != "" || !strings.Contains(reset.Text, "Approval mode: ask") {
		t.Errorf("reviewer reset without eligible local model: %q", reset.Text)
	}
	core, opts := session.core()
	budget := core.PromptBudget(opts)
	before := budget.Estimate(session.conversation.prompt)
	reply := execute("/compact")
	compacted, ok := reply.Action.(chatui.Compaction)
	if !ok || reply.Text != "" || compacted.Summary != "ok" || compacted.Stats.BeforeTokens != before ||
		compacted.Stats.AfterTokens != budget.Estimate(session.conversation.prompt) || compacted.Stats.AfterTokens >= before {
		t.Fatalf("compaction: %+v", reply.Result)
	}
	<-prompts // the summarization request
	if !slices.ContainsFunc(session.conversation.prompt, func(m api.Message) bool {
		summary, ok := agent.CompactionSummaryContent(m)
		return ok && strings.Contains(summary, "ok")
	}) {
		t.Fatal("compaction did not replace the working context")
	}
	execute("/save compact.json")
	data, err := os.ReadFile(filepath.Join(dir, "compact.json"))
	var exported api.ChatRequest
	if err != nil || json.Unmarshal(data, &exported) != nil || exported.Model != "writer" ||
		!slices.ContainsFunc(exported.Messages, func(m api.Message) bool {
			_, ok := agent.CompactionSummaryContent(m)
			return ok
		}) || strings.Contains(string(data), longRequest) {
		t.Fatalf("expected current compacted request: %v\n%s", err, data)
	}
	execute("/clear")
	if _, err := executeTask(ctx, &session, "/save"); err == nil || err.Error() != "no conversation to save" {
		t.Fatalf("/save after /clear: %v", err)
	}
	execute("fresh start")
	req = <-prompts
	if len(req.Messages) != 2 || req.Messages[1].Content != "fresh start" {
		t.Fatalf("the CLI sent unexpected history after /clear: %+v", req.Messages)
	}
	execute("/save fresh")
	data, err = os.ReadFile(filepath.Join(dir, "fresh.json"))
	if err != nil || json.Unmarshal(data, &exported) != nil || len(exported.Messages) != 3 ||
		exported.Messages[1].Content != "fresh start" || exported.Messages[2].Content != "ok" {
		t.Fatalf("saved conversation after /clear: %v\n%s", err, data)
	}
	execute("/load compact")
	if !slices.ContainsFunc(session.conversation.prompt, func(m api.Message) bool {
		_, ok := agent.CompactionSummaryContent(m)
		return ok
	}) {
		t.Fatal("load lost the compaction summary")
	}
	execute("/load fresh")
	if len(session.conversation.prompt) != 2 || session.conversation.prompt[0].Content != "fresh start" {
		t.Fatal("load did not replace the previous messages")
	}
	execute("/set parameter temperature 0.3")
	execute("/set format json")
	execute("json please")
	req = <-prompts
	if len(req.Tools) != 0 || string(req.Format) != "\"json\"" || req.Options["temperature"] != 0.3 {
		t.Fatalf("invalid JSON-mode request: %+v", req)
	}
}

func TestTaskToolsAndWorkspacePromptAreOptIn(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte("project instruction"), 0o600); err != nil {
		t.Fatal(err)
	}
	session := taskSession{dir: dir, window: 8192, info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	session.toolsOff = true
	core, opts := session.core()
	if len(core.Tools.Names()) > 0 || strings.Contains(opts.SystemPrompt, "project instruction") {
		t.Fatal("disabled tools picked up project context")
	}
	session.toolsOff = false
	session.homePending = true
	if _, opts := session.core(); strings.Contains(opts.SystemPrompt, "project instruction") {
		t.Fatal("building a compaction budget read project context before home approval")
	}
	session.homePending = false
	for _, mode := range []string{"ask", "auto", "full"} {
		session.setMode(mode)
		core, opts := session.core()
		shell := (&tools.Bash{}).Name()
		names := []string{shell, "edit", "read", "write"}
		slices.Sort(names)
		if !slices.Equal(core.Tools.Names(), names) || !strings.Contains(opts.SystemPrompt, "project instruction") {
			t.Errorf("%s: tools %v prompt %q", mode, core.Tools.Names(), opts.SystemPrompt)
		}
	}
}

func TestTaskImportAndInvokeSkill(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_SKILLS", filepath.Join(home, "destination"))
	dir := filepath.Join(home, ".codex", "skills", "release-notes")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte("---\nname: release-notes\ndescription: Write release notes.\n---\nKeep it short."), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(home, ".codex", "skills", ".system", "skill-creator"), 0o700); err != nil {
		t.Fatal(err)
	}
	session := taskSession{dir: t.TempDir(), info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	if err := session.loadSkills(t.Context(), nil); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"Imported 1 skill", "Imported 0 skills (1 already present)"} {
		reply, err := executeTask(t.Context(), &session, "/skills import codex")
		if err != nil || reply.Text != want || !slices.ContainsFunc(reply.State.Commands, func(c chatui.Command) bool {
			return c.Name == "/release-notes" && c.Description == "Write release notes."
		}) {
			t.Fatalf("%q, want %q: %v", reply.Text, want, err)
		}
	}
	for _, tc := range []struct{ in, skill, prompt string }{
		{"/release-notes write this", "release-notes", "write this"},
		{"write /release-notes now", "release-notes", "write now"},
		{"read docs/release-notes using /release-notes please", "release-notes", "read docs/release-notes using please"},
		{"read docs/release-notes", "", "read docs/release-notes"},
	} {
		got, prompt := session.skillInvocation(tc.in)
		if got != tc.skill || prompt != tc.prompt {
			t.Errorf("%q got %q, %q", tc.in, got, prompt)
		}
	}
	requests := make(chan api.ChatRequest, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			t.Errorf("unexpected request to %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var request api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		requests <- request
		json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "ok"}})
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	session.client, session.window, session.allocated = api.NewClient(base, server.Client()), 8192, 8192
	session.opts.Model = "writer"
	if _, err := executeTask(t.Context(), &session, "/release-notes write this"); err != nil {
		t.Fatal(err)
	}
	request := <-requests
	if !slices.ContainsFunc(request.Messages, func(m api.Message) bool { return m.Role == "user" && m.Content == "write this" }) ||
		!slices.ContainsFunc(request.Messages, func(m api.Message) bool { return m.Role == "tool" && strings.Contains(m.Content, "Keep it short.") }) {
		t.Fatalf("skill invocation missing prompt or instructions: %+v", request.Messages)
	}
}

func TestTaskSkillDescriptionDisplay(t *testing.T) {
	dir := t.TempDir()
	skill := filepath.Join(dir, "review")
	if err := os.Mkdir(skill, 0o700); err != nil {
		t.Fatal(err)
	}
	description := "Review\n  changes " + strings.Repeat("界", 40) + " including tests."
	data := "---\nname: review\ndescription: |\n  " + description + "\n---\nRead the diff."
	if err := os.WriteFile(filepath.Join(skill, "SKILL.md"), []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	skills, err := agent.DiscoverSkills(dir)
	if err != nil {
		t.Fatal(err)
	}
	s := taskSession{dir: dir, skills: skills, info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	want := "Review changes " + strings.Repeat("界", 20) + "…"
	reply, err := executeTask(t.Context(), &s, "/skills")
	if err != nil || !strings.Contains(reply.Text, want) || strings.Contains(reply.Text, "including tests") {
		t.Fatalf("%q, %v", reply.Text, err)
	}
	_, opts := s.core()
	if !strings.Contains(opts.SystemPrompt, "Review\nchanges "+strings.Repeat("界", 40)+" including tests.") {
		t.Fatalf("shortened skill in request: %q", opts.SystemPrompt)
	}
}

func TestTaskPromptScreens(t *testing.T) {
	s := taskSession{dir: t.TempDir(), info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	s.opts.System = "Use Go."
	run := func(text string) chatui.Reply {
		t.Helper()
		reply, err := executeTask(t.Context(), &s, text)
		if err != nil {
			t.Fatal(err)
		}
		return reply
	}
	system := run("/system")
	body, ok := system.Action.(chatui.SystemPrompt)
	if !ok || system.Text != "" || !strings.HasPrefix(string(body), "Use Go.") || body == "Use Go." {
		t.Fatalf("system screen = %+v", system.Result)
	}
	prompt := run("/prompt")
	preview, ok := prompt.Action.(chatui.Preview)
	if !ok || prompt.Text != "" || len(preview.Request.Tools) == 0 || len(preview.Request.Messages) != 1 || preview.Request.Messages[0].Content != string(body) {
		t.Fatalf("request preview = %+v", prompt.Result)
	}
	if run("/system off").Text != "Built-in prompt off" || run("/system").Action != chatui.SystemPrompt("Use Go.") {
		t.Fatal("disabling built-in prompt must keep explicit system instructions")
	}
	if run("/system on").Text != "Built-in prompt on" || run("/system").Action != body {
		t.Fatal("enabling built-in prompt did not restore full instructions")
	}
	s.homePending = true
	for _, name := range []string{"/system", "/prompt"} {
		if reply, err := executeTask(t.Context(), &s, name); err == nil || reply.Action != nil || reply.Text != "" {
			t.Fatalf("%s opened before home confirmation: %+v, %v", name, reply.Result, err)
		}
	}
}

func TestTaskLivePromptCommands(t *testing.T) {
	s := taskSession{info: &api.ShowResponse{}}
	s.opts.System = "idle instructions"
	commands := s.state().Commands
	active := chatui.Snapshot{Request: &api.ChatRequest{
		Model: "writer", Messages: []api.Message{{Role: "system", Content: "sent instructions"}, {Role: "user", Content: "current question"}},
	}}
	for _, name := range []string{"/system", "/prompt"} {
		local, ok := commands.Resolve(name).(chatui.Local)
		if !ok || local.WhenIdle == nil {
			t.Fatalf("%s should inspect locally during a run and use the session while idle", name)
		}
		if _, ok := local.Run(chatui.Snapshot{}).Action.(chatui.Notice); !ok {
			t.Fatalf("%s showed a stale preview without an active request", name)
		}
		result := local.Run(active)
		if name == "/system" {
			if result.Action != chatui.SystemPrompt("sent instructions") {
				t.Fatalf("live system prompt = %+v", result)
			}
		} else if p, ok := result.Action.(chatui.Preview); !ok || p.Estimate <= 0 || len(p.Request.Messages) != 2 || p.Request.Messages[1].Content != "current question" {
			t.Fatalf("live request = %+v", result)
		}
	}
	plain := chatui.Snapshot{Request: &api.ChatRequest{Messages: active.Request.Messages[1:]}}
	if cmd := commands.Resolve("/system").(chatui.Local); cmd.Run(plain).Action != chatui.SystemPrompt("") {
		t.Fatal("plain chat displayed a user message or idle instructions as the system prompt")
	}
	for _, name := range []string{"/system on", "/system off"} {
		if _, ok := commands.Resolve(name).(chatui.Work); !ok {
			t.Fatalf("%s must wait until idle", name)
		}
	}
}

func TestTaskCommandCatalog(t *testing.T) {
	s := taskSession{info: &api.ShowResponse{}}
	help, err := executeTask(t.Context(), &s, "/?")
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, c := range help.State.Commands {
		for _, name := range append([]string{c.Name}, c.Aliases...) {
			if names[name] || c.Description == "" || !slices.Contains(strings.Fields(help.Text), name) || help.State.Commands.Resolve(name) == nil {
				t.Errorf("duplicate, unhandled or undocumented command %q", name)
			}
			names[name] = true
			for _, arg := range append([]string{""}, c.Arguments...) {
				switch invocation := help.State.Commands.Resolve(name + " " + arg).(type) {
				case chatui.Local:
					if invocation.Run == nil {
						t.Errorf("%s %s missing local handler", name, arg)
					}
				case chatui.Work:
					if invocation.Run == nil {
						t.Errorf("%s %s missing worker handler", name, arg)
					}
				default:
					t.Errorf("%s %s has no builtin handler", name, arg)
				}
			}
		}
	}
	if !names["/new"] || !names["/quit"] || !names["/exit"] {
		t.Error("missing compatibility aliases")
	}
	for _, name := range []string{"/local", "/cloud"} {
		if names[name] || slices.Contains(strings.Fields(help.Text), name) || help.State.Commands.Resolve(name+" writer") != nil {
			t.Errorf("obsolete model command %q is still available", name)
		}
	}
}

func executeTask(ctx context.Context, s *taskSession, text string) (chatui.Reply, error) {
	state := s.state()
	in := chatui.Input{Text: text}
	switch invocation := state.Commands.Resolve(text).(type) {
	case chatui.Local:
		if invocation.WhenIdle != nil {
			in.Command = *invocation.WhenIdle
			break
		}
		view := chatui.State{SessionState: state}
		return chatui.Reply{State: state, Result: invocation.Run(view.Snapshot())}, nil
	default:
		in.Command = invocation
	}
	return s.execute(ctx, in, agent.EventSinkFunc(nil), nil)
}

func TestTaskCommandInvocation(t *testing.T) {
	s := taskSession{info: &api.ShowResponse{License: "original", Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}, web: true}
	s.setMode("ask")
	state := chatui.State{SessionState: s.state()}
	s.info.License, s.web = "replaced", false
	for _, tc := range []struct {
		text   string
		action chatui.ReplyAction
		output string
	}{
		{"/show license", nil, "original"},
		{"/web", nil, webStatus(true)},
		{"/reviewer", nil, "Approval mode: ask"},
		{"/reviewer full", chatui.PermissionMode(agent.ApprovalModeFull), ""},
		{"/reviewer full extra", chatui.Notice(reviewerUsage), ""},
		{"/reviewer model name extra", chatui.Notice(reviewerUsage), ""},
		{"/set nohistory extra", chatui.Notice("Use /set nohistory without arguments."), ""},
		{"/set width", chatui.Notice("Use /set width 120, or /set width full."), ""},
		{"/set width 5", chatui.Notice("Use /set width 120, or /set width full."), ""},
		{"/set width 120", chatui.DisplayChange{Preferences: chatui.Preferences{Width: 120}, Notice: "Width 120"}, ""},
		{"/set width full", chatui.DisplayChange{Preferences: chatui.Preferences{Width: chatui.FullWidth}, Notice: "Full width"}, ""},
		{"/set verbose", chatui.DisplayChange{Preferences: chatui.Preferences{Verbose: true}, Notice: "Stats on"}, ""},
		{"/set quiet", chatui.DisplayChange{Notice: "Stats off"}, ""},
		{"/set history", chatui.DisplayChange{Preferences: chatui.Preferences{History: true}, Notice: "History on"}, ""},
		{"/set nohistory", chatui.DisplayChange{Notice: "History off"}, ""},
		{"/set wordwrap", chatui.DisplayChange{Preferences: chatui.Preferences{WordWrap: true}, Notice: "Word wrap on"}, ""},
		{"/set nowordwrap", chatui.DisplayChange{Notice: "Word wrap off"}, ""},
		{"/new extra", chatui.Notice("Use /clear without arguments."), ""},
		{"/? show", nil, showHelp},
	} {
		t.Run(tc.text, func(t *testing.T) {
			local, ok := state.Commands.Resolve(tc.text).(chatui.Local)
			if !ok {
				t.Fatal("expected immediate handler")
			}
			got := local.Run(state.Snapshot())
			if got.Action != tc.action || !strings.Contains(got.Text, tc.output) {
				t.Fatalf("result = %+v", got)
			}
		})
	}
	for _, tc := range []struct {
		text   string
		picker bool
	}{
		{"/model", true},
		{"/model writer", false},
		{"/reviewer\tmodel", true},
		{"/reviewer model writer", false},
		{"/set parameter temperature 0.2", false},
		{"/show prompt", false},
		{"/new", true},
	} {
		invocation := state.Commands.Resolve(tc.text)
		if local, ok := invocation.(chatui.Local); ok && local.WhenIdle != nil {
			invocation = *local.WhenIdle
		}
		if work, ok := invocation.(chatui.Work); !ok || work.Run == nil || work.Opens != tc.picker {
			t.Errorf("%s: expected worker, picker=%v", tc.text, tc.picker)
		}
	}
	if s.approvals.Mode() != agent.ApprovalModeReview {
		t.Fatal("resolving a command changed the permission policy")
	}
}

func TestSettingsSayWhatTheyAre(t *testing.T) {
	s := taskSession{opts: runOptions{ThinkingControls: &model.Thinking{Values: []any{false, "none", "low", "high"}, Default: "low"}}}
	for arg, want := range map[string]string{
		"format json": "JSON on", "noformat": "JSON off", "tools on": "Tools on", "tools off": "Tools off",
		"think": "Thinking low", "think high": "Thinking high", "think none": "Thinking off", "nothink": "Thinking off",
		"parameter temperature 0.80": "Temperature 0.8", "parameter num_ctx 8192": "Num ctx 8192",
		"parameter use_mmap false": "Use mmap false", "parameter stop END ###": "Stop END, ###",
	} {
		if got, err := s.set(arg); got != want || err != nil {
			t.Errorf("/set %s: %q, %v", arg, got, err)
		}
	}
	if got, err := s.set("parameter temprature 0.8"); err == nil {
		t.Errorf("no such parameter, but it says %q", got)
	}
}

func TestTaskLocalModelNames(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/ps" {
			json.NewEncoder(w).Encode(api.ProcessResponse{})
			return
		}
		var req api.ShowRequest
		if r.URL.Path != "/api/show" || json.NewDecoder(r.Body).Decode(&req) != nil {
			t.Errorf("unexpected request: %s", r.URL.Path)
			return
		}
		info := api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion}}
		switch req.Model {
		case "cloud/literal", "writer:7b":
		case "cloud/missing":
			http.NotFound(w, r)
			return
		case "missing:cloud", "stub":
			info.RemoteHost = "https://ollama.com"
		default:
			t.Errorf("unexpected model %q", req.Model)
		}
		json.NewEncoder(w).Encode(info)
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{client: api.NewClient(base, server.Client()), cloudEnabled: true}
	ctx := t.Context()
	for _, name := range []string{"cloud/literal", "writer:7b"} {
		if _, err := s.commandModel(ctx, "/model", name); err != nil {
			t.Fatal(err)
		}
		if s.cloud || s.opts.Model != name || s.state().Model != name {
			t.Fatalf("/model %s resolved to %q (cloud %v)", name, s.opts.Model, s.cloud)
		}
		if err := s.setReviewer(ctx, name); err != nil || s.reviewer() != name {
			t.Errorf("reviewer for %q = %q, %v", name, s.reviewer(), err)
		}
	}
	s.cloudEnabled = false
	for _, name := range []string{"stub", "missing:cloud"} {
		if _, err := s.commandModel(ctx, "/model", name); err == nil || err.Error() != "cloud is disabled" || s.opts.Model != "writer:7b" || s.cloud {
			t.Errorf("/model %s with cloud disabled changed the model to %q or returned an unexpected error: %v", name, s.opts.Model, err)
		}
	}
	s.cloudEnabled = true
	if _, err := s.commandModel(ctx, "/model", "cloud/missing"); err != nil || s.opts.Model != "missing:cloud" || !s.cloud {
		t.Fatalf("cloud alias resolved to %q, %v", s.opts.Model, err)
	}
}

func TestTaskModelSystemAndThinking(t *testing.T) {
	caps := []model.Capability{model.CapabilityCompletion, model.CapabilityThinking}
	controls := &model.Thinking{Values: []any{false, "none", "high", "max"}, Default: "high"}
	requests := make(chan api.ChatRequest, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{})
		case "/api/show":
			var req api.ShowRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			json.NewEncoder(w).Encode(api.ShowResponse{
				Capabilities: caps, Thinking: controls, System: "default " + req.Model,
				Messages: []api.Message{{Role: "user", Content: "saved " + req.Model}},
			})
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			requests <- req
			json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "ok"}})
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{client: api.NewClient(base, server.Client()), dir: t.TempDir(), cloudEnabled: true}
	s.selectModel(t.Context(), "first", &api.ShowResponse{Capabilities: caps, System: "private local default"}, true)
	execute := func(text string) chatui.Reply {
		t.Helper()
		reply, err := executeTask(t.Context(), &s, text)
		if err != nil {
			t.Fatal(err)
		}
		return reply
	}
	send := func(system, first string, count int, think string) {
		t.Helper()
		in := chatui.Input{Text: "continue"}
		if think != "" {
			r := execute("/think " + think)
			in.ThinkingEffort = string(r.Action.(chatui.NextEffort))
		}
		if _, err := s.execute(t.Context(), in, agent.EventSinkFunc(nil), nil); err != nil {
			t.Fatal(err)
		}
		req := <-requests
		if len(req.Messages) != count || req.Messages[0].Role != "system" || req.Messages[0].Content != system || req.Messages[1].Content != first {
			t.Fatalf("request after switch: %+v", req.Messages)
		}
		for _, msg := range req.Messages[1:] {
			if msg.Role == "system" || strings.Contains(msg.Content, "private local default") {
				t.Fatalf("leaked system: %+v", msg)
			}
		}
		want := any(think)
		if think == "none" { // It's another name for off.
			want = false
		}
		if (req.Think == nil) != (think == "") || req.Think != nil && req.Think.Value != want {
			t.Fatalf("got think %#v, want %v", req.Think, want)
		}
	}
	execute("before")
	<-requests
	execute("/save")
	execute("/model writer:cloud")
	send("default writer:cloud", "before", 4, "none")
	execute("/model second")
	send("default second", "before", 6, "max")
	execute("/set system explicit")
	execute("/model plain")
	send("explicit", "before", 8, "")
	execute("/set system")
	execute("/model writer:cloud")
	send("", "before", 10, "")
	send("", "before", 12, "")
	execute("/load")
	send("", "before", 4, "")
}

// Some models have two names for not thinking at all. The list has one.
func TestThinkingLevels(t *testing.T) {
	for _, tc := range []struct {
		values      []any
		usual       any
		want, named string
	}{
		{[]any{false, "none", "low", "high"}, "high", "off low high", "high"},
		{[]any{false, "off", "low"}, "off", "off low", "off"},
		{[]any{"none", "low"}, "low", "none low", "low"},
		{[]any{true, false}, true, "on off", "on"},
		{nil, nil, "auto on off", ""},
	} {
		s := taskSession{opts: runOptions{ThinkingControls: &model.Thinking{Values: tc.values, Default: tc.usual}}}
		if levels, usual := s.thinkingLevels(); strings.Join(levels, " ") != tc.want || usual != tc.named {
			t.Errorf("%v: levels %q, usually %q", tc.values, levels, usual)
		}
	}
}

func TestIncompleteCompactPreservesNextTurn(t *testing.T) {
	for _, tc := range []struct {
		name   string
		done   bool
		reason string
	}{
		{"stream interrupted", false, ""},
		{"length limit", true, "length"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requests := make(chan api.ChatRequest, 2)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req api.ChatRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
				}
				requests <- req
				response := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "answer"}}
				if req.Messages[len(req.Messages)-1].Content != "continue" {
					response.Done, response.DoneReason = tc.done, tc.reason
					response.Message.Content = "partial summary"
				}
				json.NewEncoder(w).Encode(response)
			}))
			defer server.Close()
			base, _ := url.Parse(server.URL)
			s := taskSession{client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}, opts: runOptions{Model: "writer"}, window: 8192, allocated: 8192}
			original := strings.Repeat("earlier user request ", 100)
			s.conversation.load([]api.Message{{Role: "user", Content: original}, {Role: "assistant", Content: "first answer"}})
			if reply, err := executeTask(t.Context(), &s, "/compact"); err == nil || reply.Action != nil {
				t.Fatalf("incomplete compaction: %+v, %v", reply.Result, err)
			}
			<-requests
			if _, err := executeTask(t.Context(), &s, "continue"); err != nil {
				t.Fatal(err)
			}
			got := (<-requests).Messages
			if len(got) != 3 || got[0].Content != original || got[1].Content != "first answer" || got[2].Content != "continue" {
				t.Fatalf("incomplete summary replaced working context: %+v", got)
			}
		})
	}
}

func TestTaskRemoteManifestLookup(t *testing.T) {
	const alias = "my-chat:latest"
	inv := modelInventory{list: &api.ListResponse{Models: []api.ListModelResponse{{Name: alias, RemoteHost: "https://ollama.com"}, {Name: "my-chat:cloud"}}}}
	items, err := inv.items(true)
	if err != nil || len(items) != 2 || items[0].Value != alias || items[0].Name == items[1].Name {
		t.Fatalf("items: %+v, %v", items, err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			var req api.ShowRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != alias {
				t.Errorf("lookup %q, %v", req.Model, err)
			}
			json.NewEncoder(w).Encode(api.ShowResponse{RemoteHost: "https://ollama.com", RemoteModel: "base", Capabilities: []model.Capability{model.CapabilityCompletion}, Messages: []api.Message{{Role: "user", Content: "saved"}}})
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Model != alias || strings.Contains(req.Messages[0].Content, "private-dir") {
				t.Errorf("wrong reviewer or directory disclosure: %q, %v", req.Model, err)
			}
			json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"ok"}`}})
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
		}
	}))
	defer server.Close()
	u, _ := url.Parse(server.URL)
	s := taskSession{client: api.NewClient(u, server.Client()), cloudEnabled: true}
	if _, err := s.commandModel(t.Context(), "/model", items[0].Value); err != nil || s.opts.Model != alias || len(s.conversation.prompt) != 0 {
		t.Fatalf("switched to %q, %v", s.opts.Model, err)
	}
	if err := s.setReviewer(t.Context(), alias); err != nil || !s.cloudReviewer() {
		t.Fatalf("reviewer %q, %v", s.reviewer(), err)
	}
	inv.expires = time.Now().Add(modelInventoryTTL)
	s.replaceInventory(inv)
	if p, err := s.modelPicker("/model"); err != nil || p.Current != items[0].Name {
		t.Errorf("current model %q, %v", p.Current, err)
	}
	if p, err := s.reviewerPicker("/reviewer model"); err != nil || p.Current != items[0].Name {
		t.Errorf("current reviewer %q, %v", p.Current, err)
	}
	if got := s.state().Model; got != "my-chat (cloud)" {
		t.Errorf("loaded model displayed as %q", got)
	}
	s.setMode("auto")
	req := agent.ApprovalRequest{WorkingDir: "private-dir"}
	req.AddToolCall("1", "write", "", map[string]any{"path": "file"})
	if got, err := (taskApproval{session: &s}).PromptApproval(t.Context(), req); err != nil || !got.Allowed() {
		t.Fatalf("approval %+v, %v", got, err)
	}
	s.cloudEnabled = false
	if s.reviewer() != "" {
		t.Fatal("remote alias available with cloud disabled")
	}
}

func TestTaskSwitchToTextModelPreservesAttachments(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			var req api.ShowRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			caps := []model.Capability{model.CapabilityCompletion, model.CapabilityTools}
			if req.Model == "vision" {
				caps = append(caps, model.CapabilityVision)
			}
			json.NewEncoder(w).Encode(api.ShowResponse{Capabilities: caps})
		case "/api/ps":
			json.NewEncoder(w).Encode(api.ProcessResponse{})
		case "/api/chat":
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			if req.Model != "text" || !strings.Contains(req.Messages[1].Content, "Earlier question") || !strings.Contains(req.Messages[1].Content, "omitted") {
				t.Errorf("missing history in %q request", req.Model)
			}
			for _, m := range req.Messages {
				if len(m.Images) > 0 {
					t.Errorf("sent %s attachment to text model", m.Role)
				}
			}
			json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "answer"}})
		default:
			t.Errorf("unexpected request %s", r.URL.Path)
		}
	}))
	defer server.Close()
	u, _ := url.Parse(server.URL)
	s := taskSession{client: api.NewClient(u, server.Client()), info: &api.ShowResponse{}, dir: t.TempDir()}
	images := []api.ImageData{[]byte("image")}
	s.conversation.load([]api.Message{{Role: "user", Content: "Earlier question", Images: images}, {Role: "assistant", Content: "answer"}})
	reply, err := executeTask(t.Context(), &s, "/model text")
	if err != nil || !strings.Contains(reply.Text, "without attachments") {
		t.Fatalf("switch: %q, %v", reply.Text, err)
	}
	if _, err := executeTask(t.Context(), &s, "next"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.execute(t.Context(), chatui.Input{Text: "draft", Images: images}, agent.EventSinkFunc(nil), nil); err == nil {
		t.Fatal("accepted a new attachment on a text model")
	}
	if _, err := executeTask(t.Context(), &s, "/model vision"); err != nil {
		t.Fatal(err)
	}
	req, err := s.promptRequest()
	if err != nil || len(req.Messages[1].Images) != 1 || req.Messages[1].Content != "Earlier question" {
		t.Fatalf("lost original attachment on return to vision: %v", err)
	}
}

func TestRejectedReplacementPreservesSavedChat(t *testing.T) {
	s := taskSession{dir: t.TempDir(), opts: runOptions{Model: "text"}, info: &api.ShowResponse{}, client: &api.Client{}}
	messages := []api.Message{
		{Role: "user", Content: "Describe", Images: []api.ImageData{[]byte("pixels")}},
		{Role: "assistant", Content: "An image"},
		{Role: "user", Content: "And then?"},
		{Role: "assistant", Content: "Another answer"},
	}
	s.conversation.load(messages)
	in := chatui.Input{ID: 3, Back: 1, Text: "Describe again", Images: messages[0].Images}
	if _, err := s.execute(t.Context(), in, nil, nil); err == nil || !strings.Contains(err.Error(), "does not support attachments") {
		t.Fatalf("replacement error = %v", err)
	}
	if got := s.conversation.sent; len(got) != 2 || got[0].id != 1 || got[1].id != 2 || len(got[1].prompt) != 2 {
		t.Fatalf("lost edit history: %+v", got)
	}
	if _, err := executeTask(t.Context(), &s, "/save retry"); err != nil {
		t.Fatal(err)
	}
	if got := s.conversation.prompt[0].Images; len(got) != 1 || string(got[0]) != "pixels" {
		t.Fatal("lost original attachment")
	}
	// Saved requests omit attachments on text-only models.
	messages[0].Content += "\n[Attachments omitted for this text-only model.]"
	got, text, err := loadChatJSON(s.dir, "retry")
	if err != nil || text != "Loaded retry.json" || !slices.EqualFunc(got, messages, func(a, b api.Message) bool { return a.Content == b.Content && a.Role == b.Role }) {
		t.Fatalf("%q, saved messages = %+v, %v", text, got, err)
	}
}
