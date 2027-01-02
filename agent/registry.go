package agent

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/ollama/ollama/api"
)

type ToolContext struct {
	Output func(string)
	// OutputLimit estimates how many characters can fit in the next request.
	OutputLimit int
	// OutputFits checks a completed result against the remaining prompt budget.
	OutputFits func(content string, err error) bool
	WorkingDir string
	// ApprovedScope is the exact grant for this call. Unprompted, trusted
	// operations have no grant to use if their target changes.
	ApprovedScope string
	// Only attach image data when the active model accepts it.
	SupportsImages bool
	ToolCallID     string
}
type ToolResult struct {
	Content    string
	WorkingDir string
	Images     []api.ImageData
}

type Tool interface {
	Name() string
	Description() string
	Schema() api.ToolFunction
	Execute(context.Context, ToolContext, map[string]any) (ToolResult, error)
	RequiresApproval(args map[string]any, workingDir string) bool
	// ApprovalScopeIn identifies the grant remembered for this invocation.
	// An empty scope permits one-time approval only.
	ApprovalScopeIn(args map[string]any, workingDir string) string
}

type Registry struct {
	tools map[string]Tool
}

// Register adds a tool during setup. It panics for invalid or duplicate
// declarations so a tool cannot silently replace another tool's policy.
func (r *Registry) Register(tool Tool) {
	if tool == nil {
		panic("agent: cannot register a nil tool")
	}
	name := tool.Name()
	if name == "" || strings.TrimSpace(name) != name {
		panic(fmt.Sprintf("agent: invalid tool name %q", name))
	}
	if _, exists := r.tools[name]; exists {
		panic(fmt.Sprintf("agent: tool %q already registered", name))
	}
	if r.tools == nil {
		r.tools = make(map[string]Tool)
	}
	r.tools[name] = tool
}

func (r *Registry) Get(name string) (Tool, bool) {
	if r == nil {
		return nil, false
	}
	tool, ok := r.tools[name]
	return tool, ok
}

// VisitTools calls fn for each registered tool. Order is unspecified.
func (r *Registry) VisitTools(fn func(Tool)) {
	if r == nil {
		return
	}
	for _, tool := range r.tools {
		fn(tool)
	}
}

func (r *Registry) Names() []string {
	if r == nil {
		return nil
	}
	names := make([]string, 0, len(r.tools))
	for name := range r.tools {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func (r *Registry) Tools() api.Tools {
	if r == nil {
		return nil
	}
	names := r.Names()
	apiTools := make(api.Tools, 0, len(names))
	for _, name := range names {
		tool := r.tools[name]
		apiTools = append(apiTools, api.Tool{
			Type:     "function",
			Function: tool.Schema(),
		})
	}
	return apiTools
}

func (r *Registry) Execute(ctx context.Context, toolCtx ToolContext, call api.ToolCall) (ToolResult, error) {
	tool, ok := r.Get(call.Function.Name)
	if !ok {
		return ToolResult{}, fmt.Errorf("unknown tool: %s", call.Function.Name)
	}
	return tool.Execute(ctx, toolCtx, call.Function.Arguments.ToMap())
}
