package mcpclient

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// Resolver is scoped to a turn so a refused server cannot be started by
// switching commands or retrying within that turn.
func (m *Manager) Resolver(human agent.ApprovalPrompter) agent.CommandResolver {
	c := &commands{Manager: m, human: human, declined: make(map[string]bool)}
	return c.resolve
}

type operation struct {
	name string
	run  func(context.Context, string) (string, error)
}

func (op operation) Name() string                               { return "mcp " + op.name }
func (op operation) Description() string                        { return op.Name() }
func (op operation) Schema() api.ToolFunction                   { return api.ToolFunction{Name: op.Name()} }
func (operation) RequiresApproval(map[string]any, string) bool  { return false }
func (operation) ApprovalScopeIn(map[string]any, string) string { return "" }
func (op operation) Execute(ctx context.Context, tc agent.ToolContext, _ map[string]any) (agent.ToolResult, error) {
	text, err := op.run(ctx, tc.ToolCallID)
	return agent.ToolResult{Content: text}, err
}

const usage = "use mcp list, mcp search SERVER KEYWORDS, mcp call SERVER TOOL key=value, mcp reload, or load setup-mcp"

// Parse only literal arguments. Never pass a malformed MCP request to the shell.
func words(input string) ([]string, error) {
	var result []string
	var word strings.Builder
	var quote rune
	started := false
	for _, ch := range input {
		switch {
		case ch == '\n' || ch == '\r' || ch == 0:
			return nil, errors.New("run one MCP command at a time")
		case quote != 0:
			if ch == quote {
				quote = 0
			} else {
				word.WriteRune(ch)
			}
		case ch == '\'' || ch == '"':
			quote = ch
			started = true
		case unicode.IsSpace(ch):
			if started {
				result = append(result, word.String())
				word.Reset()
				started = false
			}
		case strings.ContainsRune(";&|<>`$", ch):
			return nil, errors.New("shell operators are unavailable in MCP commands")
		default:
			word.WriteRune(ch)
			started = true
		}
	}
	if quote != 0 {
		return nil, errors.New("unclosed quote in MCP command")
	}
	if started {
		result = append(result, word.String())
	}
	return result, nil
}

func (c *commands) resolve(command string) (agent.Tool, map[string]any, error) {
	fields := strings.Fields(command)
	if len(fields) == 0 || fields[0] != "mcp" {
		return nil, nil, nil
	}
	a, err := words(strings.TrimSpace(command))
	if err != nil {
		return nil, nil, err
	}
	if len(a) < 2 {
		return nil, nil, errors.New(usage)
	}
	action := a[1]
	if action == "call" {
		return c.resolveCall(a[2:])
	}
	server := ""
	args := map[string]any{}
	if len(a) > 2 {
		server = a[2]
		if !validName(server) {
			return nil, nil, errors.New("invalid MCP server name")
		}
		args["server"] = server
	}
	op := operation{name: action}
	switch {
	case action == "list" && len(a) == 2:
		op.run = func(context.Context, string) (string, error) {
			var lines []string
			for _, s := range c.List() {
				state := "available"
				if s.Disabled {
					state = "disabled"
				} else if s.Connected {
					state = "connected"
				}
				lines = append(lines, s.Name+" ("+state+")")
			}
			if len(lines) == 0 {
				return "No MCP servers configured.", nil
			}
			return strings.Join(lines, "\n"), nil
		}
	case action == "reload":
		if len(a) != 2 {
			return nil, nil, errors.New("reload takes no arguments")
		}
		op.run = func(ctx context.Context, id string) (string, error) {
			if err := c.reload(ctx, id); err != nil {
				return "", fmt.Errorf("MCP reload failed, previous connections retained: %w", err)
			}
			return "MCP configuration reloaded", nil
		}
	case action == "search" && len(a) >= 3:
		query := strings.Join(a[3:], " ")
		args["query"] = query
		op.run = func(ctx context.Context, id string) (string, error) {
			live, err := c.connect(ctx, id, server)
			if err != nil {
				return "", err
			}
			return live.search(server, query), nil
		}
	case action == "add", slices.Contains([]string{"disable", "enable", "remove", "reconnect"}, action):
		if server == "" || action != "add" && len(a) != 3 {
			return nil, nil, errors.New("specify one MCP server name")
		}
		op.run = func(ctx context.Context, id string) (string, error) { return c.change(ctx, id, action, server, a[3:]) }
	default:
		return nil, nil, errors.New(usage)
	}
	return op, args, nil
}

func (c *commands) resolveCall(words []string) (agent.Tool, map[string]any, error) {
	if len(words) == 0 {
		return nil, nil, errors.New(usage)
	}
	server, name, joined := strings.Cut(strings.TrimPrefix(words[0], "mcp__"), "__")
	params := words[1:]
	if !joined {
		if len(params) == 0 {
			return nil, nil, errors.New(usage)
		}
		name, params = params[0], params[1:]
	}
	conn := c.live[server]
	if conn == nil {
		return nil, nil, errors.New("search the server first with mcp search SERVER KEYWORDS")
	}
	tool := conn.discovered["mcp__"+server+"__"+name]
	if tool == nil {
		return nil, nil, fmt.Errorf("unknown or undiscovered tool, use mcp search %s KEYWORDS", server)
	}
	args, err := arguments(tool.Schema().Parameters, params)
	if err != nil {
		return nil, nil, err
	}
	return tool, args, nil
}

// MCP identifiers may exceed the range of an exactly representable float64.
func decodeArgument(text string, dst any) bool {
	if !json.Valid([]byte(text)) {
		return false
	}
	decoder := json.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	return decoder.Decode(dst) == nil
}

func arguments(schema api.ToolFunctionParameters, words []string) (map[string]any, error) {
	args := map[string]any{}
	if len(words) == 2 && words[0] == "--json" {
		if !decodeArgument(words[1], &args) || args == nil {
			return nil, errors.New("--json requires a quoted JSON object")
		}
	} else {
		for _, word := range words {
			key, value, ok := strings.Cut(word, "=")
			if _, exists := args[key]; !ok || exists || key == "" {
				return nil, errors.New("provide each key=value once or use --json '{...}'")
			}
			prop, _ := schema.Properties.Get(key)
			var v any = value
			if len(prop.Type) > 0 && !slices.Contains(prop.Type, "string") {
				if !decodeArgument(value, &v) {
					return nil, fmt.Errorf("invalid value for %q, expected %s", key, strings.Join(prop.Type, " or "))
				}
			}
			args[key] = v
		}
	}
	data, err := json.Marshal(schema)
	if err != nil {
		return nil, err
	}
	var js jsonschema.Schema
	if json.Unmarshal(data, &js) != nil {
		return nil, errors.New("invalid MCP tool schema")
	}
	resolved, err := js.Resolve(nil)
	if err != nil {
		return nil, errors.New("unsupported MCP tool schema")
	}
	// The validator treats json.Number as a string. Validate a decoded copy
	// and keep exact numbers for the approval and the request.
	encoded, err := json.Marshal(args)
	if err != nil {
		return nil, err
	}
	var instance any
	if err := json.Unmarshal(encoded, &instance); err != nil {
		return nil, err
	}
	if err := resolved.Validate(instance); err != nil {
		return nil, fmt.Errorf("invalid MCP tool arguments: %w", err)
	}
	return args, nil
}
