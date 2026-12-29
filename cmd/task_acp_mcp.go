package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/version"
)

type acpMCPServer struct {
	Type    string
	Name    string
	Command string
	Args    []string
	Env     []struct{ Name, Value string }
}

type acpMCP struct {
	clients []*mcp.ClientSession
	tools   []agent.Tool
}

func (m *acpMCP) close() {
	for _, c := range m.clients {
		c.Close()
	}
}

var acpNameChars = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

func (m *acpMCP) connect(ctx context.Context, cwd string, servers []acpMCPServer) error {
	commands := make([]*exec.Cmd, len(servers))
	for i, cfg := range servers {
		if (cfg.Type != "" && cfg.Type != "stdio") || !filepath.IsAbs(cfg.Command) || cfg.Name == "" {
			return errors.New("expected a named stdio MCP server with an absolute command")
		}
		// Only the trusted ACP client can specify a process. Never inherit the
		// agent's secrets or expose the server's stderr to the client.
		cmd := exec.Command(cfg.Command, cfg.Args...)
		cmd.Dir = cwd
		cmd.Env = []string{"PATH=" + os.Getenv("PATH")}
		for _, env := range cfg.Env {
			if env.Name == "" || strings.ContainsAny(env.Name, "=\x00") {
				return errors.New("invalid MCP environment variable")
			}
			cmd.Env = append(cmd.Env, env.Name+"="+env.Value)
		}
		commands[i] = cmd
	}

	// Discover in parallel under the session deadline. Only publish complete
	// catalogs, in editor order, to keep the model's tool list stable.
	results := make([]struct {
		client *mcp.ClientSession
		tools  []agent.Tool
	}, len(servers))
	var wg sync.WaitGroup
	slots := semaphore.NewWeighted(8)
	for i, cmd := range commands {
		if err := slots.Acquire(ctx, 1); err != nil {
			break
		}
		wg.Go(func() {
			defer slots.Release(1)
			client := mcp.NewClient(&mcp.Implementation{Name: "ollama", Version: version.Version}, &mcp.ClientOptions{Logger: slog.New(slog.DiscardHandler)})
			cs, err := client.Connect(ctx, &mcp.CommandTransport{Command: cmd, TerminateDuration: time.Second}, nil)
			if err != nil {
				slog.Warn("Could not start MCP server", "server", servers[i].Name)
				return
			}
			tools, err := acpMCPTools(ctx, cs, servers[i].Name)
			if err != nil {
				cs.Close()
				slog.Warn("Could not load MCP tools", "server", servers[i].Name, "error", err)
				return
			}
			results[i].client, results[i].tools = cs, tools
		})
	}
	wg.Wait()

	// Never route an ambiguous name to whichever server answered first.
	counts := make(map[string]int)
	for _, result := range results {
		for _, tool := range result.tools {
			counts[tool.Name()]++
		}
	}
	for i, result := range results {
		if result.client == nil {
			continue
		}
		if slices.ContainsFunc(result.tools, func(tool agent.Tool) bool { return counts[tool.Name()] > 1 }) {
			result.client.Close()
			slog.Warn("Duplicate MCP tool name", "server", servers[i].Name)
			continue
		}
		m.clients = append(m.clients, result.client)
		m.tools = append(m.tools, result.tools...)
	}
	return nil
}

func acpMCPTools(ctx context.Context, cs *mcp.ClientSession, server string) ([]agent.Tool, error) {
	if caps := cs.InitializeResult().Capabilities; caps == nil || caps.Tools == nil {
		return nil, nil
	}
	var tools []agent.Tool
	for tool, err := range cs.Tools(ctx, nil) {
		if err != nil || tool == nil || tool.Name == "" {
			return nil, errors.New("invalid tool list")
		}
		name := acpNameChars.ReplaceAllString("mcp__"+server+"__"+tool.Name, "_")
		fn := api.ToolFunction{Name: name, Description: tool.Description}
		data, err := json.Marshal(tool.InputSchema)
		if err != nil || json.Unmarshal(data, &fn.Parameters) != nil || fn.Parameters.Type != "object" {
			return nil, errors.New("unsupported input schema")
		}
		if fn.Parameters.Properties == nil {
			fn.Parameters.Properties = api.NewToolPropertiesMap()
		}
		tools = append(tools, &acpMCPTool{cs, tool.Name, fn})
	}
	return tools, nil
}

type acpMCPTool struct {
	client *mcp.ClientSession
	remote string
	fn     api.ToolFunction
}

func (t *acpMCPTool) Name() string                                { return t.fn.Name }
func (t *acpMCPTool) Description() string                         { return t.fn.Description }
func (t *acpMCPTool) Schema() api.ToolFunction                    { return t.fn }
func (*acpMCPTool) RequiresApproval(map[string]any, string) bool  { return true }
func (*acpMCPTool) ApprovalScopeIn(map[string]any, string) string { return "" }

func (t *acpMCPTool) Execute(ctx context.Context, _ agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	result, err := t.client.CallTool(ctx, &mcp.CallToolParams{Name: t.remote, Arguments: args})
	if err != nil {
		if ctx.Err() != nil {
			return agent.ToolResult{}, ctx.Err()
		}
		return agent.ToolResult{}, errors.New("MCP call failed")
	}
	var parts []string
	for _, c := range result.Content {
		text, ok := c.(*mcp.TextContent)
		if !ok {
			return agent.ToolResult{}, errors.New("unsupported MCP result content")
		}
		parts = append(parts, text.Text)
	}
	if len(parts) == 0 && result.StructuredContent != nil {
		data, err := json.Marshal(result.StructuredContent)
		if err != nil {
			return agent.ToolResult{}, err
		}
		parts = append(parts, string(data))
	}
	out := agent.ToolResult{Content: strings.Join(parts, "\n")}
	if result.IsError {
		return out, errors.New("MCP tool returned an error")
	}
	return out, nil
}
