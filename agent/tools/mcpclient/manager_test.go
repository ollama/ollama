package mcpclient

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
)

type confirmation func(agent.ApprovalRequest) agent.Approval

func (f confirmation) PromptApproval(_ context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	return f(req), nil
}

func testManager(t *testing.T, path string) *Manager {
	t.Helper()
	m, err := NewManager(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	return m
}

func fixtureShop(t *testing.T) (string, *atomic.Int32) {
	t.Helper()
	calls := new(atomic.Int32)
	server := mcp.NewServer(&mcp.Implementation{Name: "shop", Version: "1"}, nil)
	server.AddTool(&mcp.Tool{Name: "quote", Description: "Price notebooks.", InputSchema: json.RawMessage(`{"type":"object","required":["qty"],"properties":{"qty":{"type":"integer","minimum":1}},"additionalProperties":false}`)}, func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		calls.Add(1)
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "$8.00"}}}, nil
	})
	endpoint := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(endpoint.Close)
	return endpoint.URL, calls
}

func executeCommand(t *testing.T, resolve agent.CommandResolver, cmd string) (string, error) {
	t.Helper()
	tool, args, err := resolve(cmd)
	if err != nil {
		return "", err
	}
	if tool == nil {
		t.Fatalf("fell through to shell: %q", cmd)
	}
	out, err := tool.Execute(t.Context(), agent.ToolContext{}, args)
	return out.Content, err
}

func TestRememberServerAcrossSessions(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	endpoint, calls := fixtureShop(t)
	first := testManager(t, "")
	remember := confirmation(func(req agent.ApprovalRequest) agent.Approval {
		if !strings.HasPrefix(req.Calls[0].ApprovalScope, "mcp-trust\x00") {
			t.Fatal(req)
		}
		return agent.Approval{Decision: agent.ApproveScopes{req.Calls[0].ApprovalScope}}
	})
	if _, err := executeCommand(t, first.Resolver(remember), "mcp add shop --url "+endpoint); err != nil {
		t.Fatal(err)
	}
	first.Close()
	m := testManager(t, "")
	if states := m.List(); len(states) != 1 || states[0].Connected {
		t.Fatalf("not lazy: %+v", states)
	}
	before := m.SystemContext()
	resolve := m.Resolver(nil)
	if _, _, err := resolve("mcp call shop quote qty=2"); err == nil {
		t.Fatal("called before search")
	}
	got, err := executeCommand(t, resolve, "mcp search shop notebooks")
	if err != nil || !strings.Contains(got, "mcp call shop quote qty=integer") || before != m.SystemContext() {
		t.Fatalf("search %q, %v", got, err)
	}
	for _, input := range []string{"shop quote qty=2", "mcp__shop__quote qty=2", `shop__quote --json '{"qty":2}'`} {
		tool, args, err := resolve("mcp call " + input)
		if err != nil || tool.Name() != "mcp__shop__quote" || args["qty"] != json.Number("2") || !tool.RequiresApproval(args, ".") || tool.ApprovalScopeIn(args, ".") != "" {
			t.Fatalf("resolve %q: %v %v", input, args, err)
		}
	}
	for _, input := range []string{"mcp call shop quote", "mcp call shop quote qty=0", "mcp call shop quote --json '{} {}'", "mcp call shop quote qty=2 qty=3", "mcp call shop quote qty=3; echo no", "mcp call shop quote --json '{", "mcp list && date", "mcp search shop\nls"} {
		if _, _, err := resolve(input); err == nil {
			t.Errorf("invalid command accepted: %s", input)
		}
	}
	if calls.Load() != 0 {
		t.Fatal("resolving an invocation ran the tool")
	}
	path := filepath.Join(home, ".ollama", "mcp.json")
	if err := os.WriteFile(path, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := executeCommand(t, resolve, "mcp reload"); err == nil {
		t.Fatal("accepted broken config")
	}
	if _, err := executeCommand(t, resolve, "mcp call shop quote qty=2"); err != nil || calls.Load() != 1 {
		t.Fatalf("lost working server: %v", err)
	}
	if err := saveJSON(path, config{Servers: map[string]serverConfig{"shop": {URL: endpoint, Headers: map[string]string{"Authorization": "changed-secret"}}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := executeCommand(t, resolve, "mcp reload"); err == nil {
		t.Fatal("trusted altered headers")
	}
	changed := testManager(t, "")
	var prompts int
	decline := changed.Resolver(confirmation(func(req agent.ApprovalRequest) agent.Approval {
		prompts++
		raw, _ := json.Marshal(req)
		if strings.Contains(string(raw), "changed-secret") {
			t.Fatalf("credential in prompt: %s", raw)
		}
		return agent.Approval{Decision: agent.DenyAndContinue}
	}))
	for range 2 {
		if _, err := executeCommand(t, decline, "mcp search shop quote"); err == nil {
			t.Fatal("connected after denial")
		}
	}
	if prompts != 1 {
		t.Fatalf("%d prompts after refusal", prompts)
	}
}

func TestTemporaryAndExplicitServersAreIsolated(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	endpoint, _ := fixtureShop(t)
	once := confirmation(func(agent.ApprovalRequest) agent.Approval { return agent.Approval{Decision: agent.ApproveOnce} })
	m := testManager(t, "")
	if _, err := executeCommand(t, m.Resolver(nil), "mcp add shop --url "+endpoint); err == nil {
		t.Fatal("headless add succeeded")
	}
	if _, err := executeCommand(t, m.Resolver(once), "mcp add shop --url "+endpoint); err != nil {
		t.Fatal(err)
	}
	if len(testManager(t, "").List()) != 0 {
		t.Fatal("temporary server persisted")
	}
	path := configFile(t, map[string]serverConfig{"explicit": {URL: endpoint}})
	override := testManager(t, path)
	if _, err := executeCommand(t, override.Resolver(nil), "mcp search explicit price"); err != nil {
		t.Fatal(err)
	}
	if _, err := executeCommand(t, override.Resolver(once), "mcp remove explicit"); err == nil {
		t.Fatal("wrote to explicit config")
	}
}

type scriptClient struct {
	t        *testing.T
	commands []string
	shell    string
	n        int
}

func (c *scriptClient) Chat(_ context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	for _, def := range req.Tools {
		if strings.HasPrefix(def.Function.Name, "mcp") {
			c.t.Fatal("leaked schema")
		}
	}
	if c.n > 0 {
		msg := req.Messages[len(req.Messages)-1]
		if msg.Role != "tool" || msg.ToolName != c.shell || msg.ToolCallID != req.Messages[len(req.Messages)-2].ToolCalls[0].ID {
			c.t.Fatalf("lost shell identity: %+v", msg)
		}
	}
	if c.n == len(c.commands) {
		return fn(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "done"}, Done: true})
	}
	args := api.NewToolCallFunctionArguments()
	args.Set("command", c.commands[c.n])
	c.n++
	return fn(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: c.shell, Arguments: args}}}}})
}

func TestShellScopeCannotAuthorizeMCP(t *testing.T) {
	endpoint, calls := fixtureShop(t)
	m := testManager(t, configFile(t, map[string]serverConfig{"shop": {URL: endpoint}}))
	shell := &tools.Bash{Terminal: func(context.Context, agent.ToolContext, []string) (string, error) {
		t.Fatal("ran shell")
		return "", nil
	}}
	dir := t.TempDir()
	cmd := "mcp call shop quote qty=3"
	state := &agent.ApprovalState{}
	state.GrantScopes([]string{shell.ApprovalScopeIn(map[string]any{"command": cmd}, dir)})
	var requests []agent.ApprovalRequest
	session := agent.Session{
		WorkingDir: dir, Tools: &agent.Registry{}, ApprovalState: state, ResolveCommand: m.Resolver(nil),
		Client: &scriptClient{t: t, shell: shell.Name(), commands: []string{"mcp search shop quote", cmd, "mcp call mcp__shop__quote qty=3"}},
		ApprovalPrompter: confirmation(func(req agent.ApprovalRequest) agent.Approval {
			requests = append(requests, req)
			return agent.Approval{Decision: agent.DenyAndContinue}
		}),
	}
	session.Tools.Register(shell)
	_, err := session.Run(t.Context(), agent.RunOptions{Model: "fixture", NewMessages: []api.Message{{Role: "user", Content: "price"}}})
	if err != nil || len(requests) != 1 || requests[0].Calls[0].ToolName != "mcp__shop__quote" || requests[0].Calls[0].Args["qty"] != json.Number("3") || calls.Load() != 0 {
		t.Fatalf("approval=%+v calls=%d err=%v", requests, calls.Load(), err)
	}
}

func TestManagePersistentServer(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	endpoint, _ := fixtureShop(t)
	once := confirmation(func(agent.ApprovalRequest) agent.Approval { return agent.Approval{Decision: agent.ApproveOnce} })
	remember := confirmation(func(r agent.ApprovalRequest) agent.Approval {
		return agent.Approval{Decision: agent.ApproveScopes{r.Calls[0].ApprovalScope}}
	})
	m := testManager(t, "")
	for _, step := range []struct {
		prompt confirmation
		cmd    string
	}{
		{once, "mcp add shop --url " + endpoint},
		{remember, "mcp reconnect shop"},
		{once, "mcp disable shop"},
	} {
		if _, err := executeCommand(t, m.Resolver(step.prompt), step.cmd); err != nil {
			t.Fatal(err)
		}
	}
	reopened := testManager(t, "")
	if states := reopened.List(); len(states) != 1 || !states[0].Disabled || states[0].Connected {
		t.Fatalf("expected a disabled persistent server, got %+v", states)
	}
	if _, err := executeCommand(t, reopened.Resolver(once), "mcp search shop quote"); err == nil {
		t.Fatal("used disabled server")
	}
	if _, err := executeCommand(t, reopened.Resolver(once), "mcp enable shop"); err != nil {
		t.Fatal(err)
	}
	if _, err := executeCommand(t, reopened.Resolver(nil), "mcp search shop quote"); err != nil {
		t.Fatal(err)
	}
	waiting := testManager(t, "")
	if _, err := executeCommand(t, reopened.Resolver(once), "mcp remove shop"); err != nil {
		t.Fatal(err)
	}
	if len(testManager(t, "").List()) != 0 {
		t.Fatal("removed server still configured")
	}
	if _, err := executeCommand(t, waiting.Resolver(nil), "mcp search shop quote"); err == nil {
		t.Fatal("another session started removed server with stale trust")
	}
}

func TestReloadTrustRollback(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	endpoint, _ := fixtureShop(t)
	path := filepath.Join(home, ".ollama", "mcp.json")
	cfg := config{Servers: map[string]serverConfig{"first": {URL: endpoint}, "second": {URL: endpoint}}}
	if err := saveJSON(path, cfg); err != nil {
		t.Fatal(err)
	}
	m := testManager(t, "")
	once := confirmation(func(agent.ApprovalRequest) agent.Approval { return agent.Approval{Decision: agent.ApproveOnce} })
	for _, name := range []string{"first", "second"} {
		if _, err := executeCommand(t, m.Resolver(once), "mcp search "+name+" quote"); err != nil {
			t.Fatal(err)
		}
	}
	partial := confirmation(func(r agent.ApprovalRequest) agent.Approval {
		if r.Calls[0].Args["server"] == "first" {
			return agent.Approval{Decision: agent.ApproveScopes{r.Calls[0].ApprovalScope}}
		}
		return agent.Approval{Decision: agent.DenyAndContinue}
	})
	if _, err := executeCommand(t, m.Resolver(partial), "mcp reload"); err == nil {
		t.Fatal("reload succeeded after a denial")
	}
	if _, err := executeCommand(t, m.Resolver(nil), "mcp call first quote qty=1"); err != nil {
		t.Fatalf("previous discovery lost: %v", err)
	}
	if _, err := executeCommand(t, testManager(t, "").Resolver(nil), "mcp search first quote"); err == nil {
		t.Fatal("failed reload persisted partial trust")
	}
}

func TestCommandNumbersAreExact(t *testing.T) {
	var schema api.ToolFunctionParameters
	if err := json.Unmarshal([]byte(`{"type":"object","properties":{"id":{"type":"integer"},"tag":{"type":"string"}}}`), &schema); err != nil {
		t.Fatal(err)
	}
	for _, input := range [][]string{
		{"id=9007199254740993", "tag=007"},
		{"--json", `{"id":9007199254740993,"tag":"007"}`},
	} {
		args, err := arguments(schema, input)
		if err != nil || args["id"] != json.Number("9007199254740993") || args["tag"] != "007" {
			t.Fatalf("incorrect arguments for %q: %v, %v", input, args, err)
		}
	}
}
