package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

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
	seen := make(map[string]bool)
	for _, cfg := range servers {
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
		client := mcp.NewClient(&mcp.Implementation{Name: "ollama", Version: version.Version}, &mcp.ClientOptions{Logger: slog.New(slog.DiscardHandler)})
		cs, err := client.Connect(ctx, &mcp.CommandTransport{Command: cmd, TerminateDuration: time.Second}, nil)
		if err != nil {
			return fmt.Errorf("cannot connect to stdio MCP server %q", cfg.Name)
		}
		m.clients = append(m.clients, cs)
		caps := cs.InitializeResult().Capabilities
		if caps == nil || caps.Tools == nil {
			continue
		}
		for tool, err := range cs.Tools(ctx, nil) {
			if err != nil || tool == nil || tool.Name == "" {
				return fmt.Errorf("cannot list tools from MCP server %q", cfg.Name)
			}
			name := acpNameChars.ReplaceAllString("mcp__"+cfg.Name+"__"+tool.Name, "_")
			if seen[name] {
				return fmt.Errorf("duplicate MCP tool %q", name)
			}
			seen[name] = true
			fn := api.ToolFunction{Name: name, Description: tool.Description}
			data, err := json.Marshal(tool.InputSchema)
			if err != nil || json.Unmarshal(data, &fn.Parameters) != nil || fn.Parameters.Type != "object" {
				return fmt.Errorf("unsupported input schema for MCP tool %q", name)
			}
			if fn.Parameters.Properties == nil {
				fn.Parameters.Properties = api.NewToolPropertiesMap()
			}
			m.tools = append(m.tools, &acpMCPTool{cs, tool.Name, fn})
		}
	}
	return nil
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
		if text, ok := c.(*mcp.TextContent); ok {
			parts = append(parts, text.Text)
		}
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
	if len(parts) == 0 && len(result.Content) != 0 {
		return out, errors.New("unsupported MCP result content")
	}
	return out, nil
}
