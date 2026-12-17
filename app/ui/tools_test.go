//go:build windows || darwin

package ui

import (
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// TestEachFetch checks every web page asks, and a web search can be always
// allowed.
func TestEachFetch(t *testing.T) {
	var r agent.Registry
	r.Register(&eachFetch{})
	r.Register(&tools.WebSearch{})
	for name, want := range map[string]string{"web_fetch": "", "web_search": "Always allow web searches"} {
		tool, ok := r.Get(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		args := map[string]any{"url": "https://ollama.com", "query": "ollama"}
		if !tool.RequiresApproval(args, "") {
			t.Errorf("%s doesn't ask", name)
		}
		if got := alwaysLabel(agent.ApprovalToolCall{ToolName: name, ApprovalScope: tool.ApprovalScopeIn(args, "")}); got != want {
			t.Errorf("%s: always = %q, want %q", name, got, want)
		}
	}
}
