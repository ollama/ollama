// Package mcpclient adapts a session's explicitly configured MCP servers to agent tools.
package mcpclient

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/version"
)

type Server struct {
	Name      string
	Transport mcp.Transport
}

type Servers struct {
	Tools    []agent.Tool
	sessions []*mcp.ClientSession
}

// Open takes a fixed snapshot of the tools so a server cannot change its
// advertised actions between a model request and an approval.
func Open(ctx context.Context, config []Server) (*Servers, error) {
	if len(config) == 0 {
		return nil, nil
	}
	servers := &Servers{}
	seen := make(map[string]bool)
	for _, server := range config {
		if err := servers.connect(ctx, server, seen); err != nil {
			servers.Close()
			return nil, fmt.Errorf("MCP server %q: %w", server.Name, err)
		}
	}
	return servers, nil
}

func (s *Servers) Close() {
	if s == nil {
		return
	}
	for _, session := range s.sessions {
		session.Close()
	}
}

func (s *Servers) connect(ctx context.Context, server Server, seen map[string]bool) error {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if err := ctx.Err(); err != nil {
		return err
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "ollama", Version: version.Version}, &mcp.ClientOptions{
		Capabilities: &mcp.ClientCapabilities{}, Logger: slog.New(slog.DiscardHandler),
	})
	session, err := client.Connect(ctx, server.Transport, nil)
	if err != nil {
		return transportError(ctx, "connect", err)
	}
	s.sessions = append(s.sessions, session)
	if caps := session.InitializeResult().Capabilities; caps == nil || caps.Tools == nil {
		return nil
	}
	for def, err := range session.Tools(ctx, nil) {
		if err != nil {
			return transportError(ctx, "list tools", err)
		}
		fn, err := toolSchema(server.Name, def)
		if err != nil {
			return err
		}
		if seen[fn.Name] {
			return fmt.Errorf("duplicate tool name %s", fn.Name)
		}
		seen[fn.Name] = true
		s.Tools = append(s.Tools, &tool{session: session, remote: def.Name, fn: fn})
	}
	return nil
}

// Transport errors can include a command line, endpoint credentials or a raw HTTP body.
func transportError(ctx context.Context, operation string, err error) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, exec.ErrNotFound) {
		return errors.New("server executable not found")
	}
	return fmt.Errorf("could not %s, check the MCP server and its configuration", operation)
}

var invalidNameChars = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

func toolSchema(server string, def *mcp.Tool) (api.ToolFunction, error) {
	if def == nil || def.Name == "" {
		return api.ToolFunction{}, errors.New("invalid tool name")
	}
	name := invalidNameChars.ReplaceAllString("mcp__"+server+"__"+def.Name, "_")
	// Keep the model-facing name within the 64-byte limit used by some providers.
	if len(name) > 64 {
		sum := sha256.Sum256([]byte(name))
		name = fmt.Sprintf("%.51s_%x", name, sum[:6])
	}
	fn := api.ToolFunction{Name: name, Description: def.Description}
	data, err := json.Marshal(def.InputSchema)
	if err != nil || json.Unmarshal(data, &fn.Parameters) != nil || fn.Parameters.Type != "object" {
		return api.ToolFunction{}, fmt.Errorf("%s has an invalid input schema", name)
	}
	if fn.Parameters.Properties == nil {
		fn.Parameters.Properties = api.NewToolPropertiesMap()
	}
	return fn, nil
}

type tool struct {
	session *mcp.ClientSession
	remote  string
	fn      api.ToolFunction
}

func (t *tool) Name() string             { return t.fn.Name }
func (t *tool) Description() string      { return t.fn.Description }
func (t *tool) Schema() api.ToolFunction { return t.fn }

// A server's readOnlyHint is not a trust boundary. Each action needs its own decision.
func (*tool) RequiresApproval(map[string]any, string) bool  { return true }
func (*tool) ApprovalScopeIn(map[string]any, string) string { return "" }

func (t *tool) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	if args == nil {
		args = map[string]any{}
	}
	result, err := t.session.CallTool(ctx, &mcp.CallToolParams{Name: t.remote, Arguments: args})
	if err != nil {
		return agent.ToolResult{}, transportError(ctx, "call "+t.Name(), err)
	}
	var out agent.ToolResult
	var parts []string
	for _, content := range result.Content {
		switch c := content.(type) {
		case *mcp.TextContent:
			parts = append(parts, c.Text)
		case *mcp.EmbeddedResource:
			if c.Resource != nil && c.Resource.Text != "" {
				parts = append(parts, c.Resource.Text)
			} else {
				parts = append(parts, "[binary resource omitted]")
			}
		case *mcp.ResourceLink:
			parts = append(parts, c.URI)
		case *mcp.ImageContent:
			if tc.SupportsImages {
				out.Images = append(out.Images, c.Data)
			} else {
				parts = append(parts, "[image omitted]")
			}
		default:
			parts = append(parts, "[unsupported MCP content omitted]")
		}
	}
	if result.StructuredContent != nil {
		data, err := json.Marshal(result.StructuredContent)
		if err != nil {
			return agent.ToolResult{}, errors.New("invalid structured MCP result")
		}
		if !slices.Contains(parts, string(data)) {
			parts = append(parts, string(data))
		}
	}
	out.Content = strings.Join(parts, "\n")
	if result.IsError {
		return out, errors.New("MCP tool failed")
	}
	return out, nil
}
