package mcpclient

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ollama/ollama/agent"
)

func configFile(t *testing.T, servers map[string]serverConfig) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "servers.json")
	data, err := json.Marshal(map[string]any{"mcpServers": servers})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestHTTPTools(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "docs", Version: "1"}, nil)
	server.AddTool(&mcp.Tool{
		Name: "read", Description: "Read an issue", Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
		InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"integer","minimum":1}},"required":["id"],"additionalProperties":false}`),
	}, func(_ context.Context, req *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		var in struct{ ID int }
		if err := json.Unmarshal(req.Params.Arguments, &in); err != nil {
			return nil, err
		}
		if in.ID != 7 {
			return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: "No such issue"}}}, nil
		}
		return &mcp.CallToolResult{
			Content: []mcp.Content{
				&mcp.TextContent{Text: "Issue seven"},
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte("image")},
			},
			StructuredContent: map[string]any{"open": true},
		}, nil
	})
	handler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil)
	var closed atomic.Bool
	endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer private-key" {
			t.Error("missing server credential")
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if r.Method == http.MethodDelete {
			closed.Store(true)
		}
		handler.ServeHTTP(w, r)
	}))
	defer endpoint.Close()
	t.Setenv("MCP_TOKEN", "private-key")
	path := configFile(t, map[string]serverConfig{"docs": {URL: endpoint.URL, Headers: map[string]string{"Authorization": "Bearer ${MCP_TOKEN}"}}})
	s, err := OpenFile(t.Context(), path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		s.Close()
		if !closed.Load() {
			t.Error("the client did not terminate its HTTP session")
		}
	}()
	if len(s.Tools) != 1 {
		t.Fatalf("got %d tools", len(s.Tools))
	}
	read := s.Tools[0]
	fn := read.Schema()
	id, ok := fn.Parameters.Properties.Get("id")
	if fn.Name != "mcp__docs__read" || !ok || id.Extra["minimum"] != json.Number("1") || fn.Parameters.Extra["additionalProperties"] != false {
		t.Fatalf("lost name or schema: %v", fn)
	}
	args := map[string]any{"id": 7}
	if !read.RequiresApproval(args, ".") || read.ApprovalScopeIn(args, ".") != "" {
		t.Fatal("MCP read was trusted or could grant access to unrelated calls")
	}
	got, err := read.Execute(t.Context(), agent.ToolContext{SupportsImages: true}, args)
	if err != nil || got.Content != "Issue seven\n{\"open\":true}" || len(got.Images) != 1 || string(got.Images[0]) != "image" {
		t.Fatalf("MCP response: %+v, %v", got, err)
	}
	got, err = read.Execute(t.Context(), agent.ToolContext{}, args)
	if err != nil || len(got.Images) != 0 || !strings.Contains(got.Content, "[image omitted]") {
		t.Fatalf("text-only model: %+v, %v", got, err)
	}
	got, err = read.Execute(t.Context(), agent.ToolContext{}, nil)
	if err == nil || got.Content != "No such issue" {
		t.Fatalf("tool failure treated as success or lost: %+v, %v", got, err)
	}
}

func TestDiscoveryFailureClosesSessions(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "issues", Version: "1"}, &mcp.ServerOptions{PageSize: 1})
	for _, name := range []string{"get.issue", "get_issue"} {
		server.AddTool(&mcp.Tool{Name: name, InputSchema: map[string]string{"type": "object"}}, func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			t.Error("discovery executed a tool")
			return nil, nil
		})
	}
	handler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil)
	var closed atomic.Bool
	endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			closed.Store(true)
		}
		handler.ServeHTTP(w, r)
	}))
	defer endpoint.Close()
	s, err := OpenFile(t.Context(), configFile(t, map[string]serverConfig{"issues": {URL: endpoint.URL}}))
	if err == nil {
		s.Close()
		t.Fatal("accepted colliding tools on separate pages")
	}
	if !strings.Contains(err.Error(), "duplicate tool name") || !closed.Load() {
		t.Fatalf("discovery failed without cleanup: err=%v closed=%v", err, closed.Load())
	}
}

func TestCancelCall(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "slow", Version: "1"}, nil)
	started, stopped := make(chan struct{}), make(chan struct{})
	server.AddTool(&mcp.Tool{Name: "wait", InputSchema: map[string]string{"type": "object"}}, func(ctx context.Context, _ *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		close(started)
		defer close(stopped)
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(5 * time.Second):
			return nil, errors.New("not canceled")
		}
	})
	endpoint := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
	defer endpoint.Close()
	s, err := OpenFile(t.Context(), configFile(t, map[string]serverConfig{"jobs": {URL: endpoint.URL}}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := s.Tools[0].Execute(ctx, agent.ToolContext{}, nil)
		done <- err
	}()
	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("server never received the call")
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("call returned %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("canceled tool did not return")
	}
	select {
	case <-stopped:
	case <-time.After(3 * time.Second):
		t.Fatal("server did not receive cancellation")
	}
}

func TestConfigErrors(t *testing.T) {
	for _, config := range []serverConfig{
		{Command: "example", URL: "https://example.org"},
		{URL: "http://example.org"},
		{URL: "https://user:private@example.org"},
		{Command: "example", Headers: map[string]string{"Authorization": "private"}},
		{Command: "example", Env: map[string]string{"INVALID=KEY": "private"}},
		{URL: "https://example.org", Headers: map[string]string{"Authorization": "Bearer ${MCP_TEST_MISSING_VARIABLE}"}},
	} {
		if _, err := config.transport(); err == nil || strings.Contains(err.Error(), "private") {
			t.Errorf("invalid config accepted or exposed secret: %v", err)
		}
	}
}

func TestNoCredentialRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("followed redirect from configured endpoint")
	}))
	defer target.Close()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer server.Close()
	path := configFile(t, map[string]serverConfig{"docs": {URL: server.URL + "/private-token"}})
	if _, err := OpenFile(t.Context(), path); err == nil || strings.Contains(err.Error(), "private-token") {
		t.Fatalf("unexpected redirect result: %v", err)
	}
}

func TestToolNames(t *testing.T) {
	long := strings.Repeat("tool", 20)
	names := map[string]bool{}
	for _, name := range []string{"write", "get.issue", long + "a", long + "b"} {
		fn, err := toolSchema("team", &mcp.Tool{Name: name, InputSchema: map[string]string{"type": "object"}})
		if err != nil || len(fn.Name) > 64 || !strings.HasPrefix(fn.Name, "mcp__team__") || names[fn.Name] || fn.Parameters.Properties == nil {
			t.Fatalf("unexpected name or empty schema: %+v, %v", fn, err)
		}
		names[fn.Name] = true
	}
}
