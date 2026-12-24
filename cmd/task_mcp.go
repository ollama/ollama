package cmd

import (
	"context"
	"fmt"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
)

func (t *taskSession) hasMCP() bool {
	return t.mcp != nil || t.mcpManager != nil && len(t.mcpManager.List()) != 0
}

func (t *taskSession) mcpRoute(_, arg string) chatui.Invocation {
	return chatui.InteractiveWork(func(ctx context.Context, human agent.ApprovalPrompter) (chatui.Result, error) {
		if !t.enabled() || t.homePending {
			return chatui.Result{}, fmt.Errorf("enable tools and confirm folder access to use MCP")
		}
		action, name := chatui.SplitCommand(arg)
		if action == "" || arg == "list" || action == "manage" {
			return t.mcpPicker(name)
		}
		if arg == "add" {
			if t.mcpManager.ReadOnly() {
				return chatui.Result{}, fmt.Errorf("--mcp-config is read-only")
			}
			return chatui.Result{Action: chatui.Draft{Text: "/mcp add ", Hint: "NAME --url URL or NAME --command /absolute/path [args]"}}, nil
		}
		if action == "browse" {
			list, err := t.mcpManager.Browse(ctx, name, human)
			if err != nil {
				return chatui.Result{}, err
			}
			return chatui.Result{Action: chatui.ToolList{Title: name, Text: list}}, nil
		}
		switch action {
		case "add", "reload", "enable", "disable", "remove", "reconnect":
			tool, args, err := t.mcpManager.Resolver(human)("mcp " + arg)
			if err != nil {
				return chatui.Result{}, err
			}
			result, err := tool.Execute(ctx, agent.ToolContext{}, args)
			if err != nil {
				return chatui.Result{}, err
			}
			return chatui.Result{Action: chatui.Notice(result.Content)}, nil
		default:
			return chatui.Result{}, fmt.Errorf("use /mcp to manage servers or /mcp add NAME --url URL")
		}
	})
}

func (t *taskSession) mcpPicker(name string) (chatui.Result, error) {
	picker := chatui.Picker{Command: "/mcp", Title: "MCP servers"}
	add := func(label, value, desc string) {
		picker.Items = append(picker.Items, tui.SelectItem{Name: label, Value: value, Description: desc})
	}
	for _, s := range t.mcpManager.List() {
		status := "Available"
		if s.Disabled {
			status = "Disabled"
		} else if s.Connected {
			status = fmt.Sprintf("Connected · %d tools", s.Count)
		}
		if name == "" {
			add(s.Name+"  ·  "+status, "manage "+s.Name, "")
			continue
		}
		if name != s.Name {
			continue
		}
		picker.Title = name + " · " + status
		if !s.Disabled {
			add("Browse tools", "browse "+name, "")
			add("Reconnect", "reconnect "+name, "")
		}
		if !t.mcpManager.ReadOnly() {
			if s.Disabled {
				add("Enable", "enable "+name, "")
			} else {
				add("Disable", "disable "+name, "")
			}
			add("Remove", "remove "+name, "")
		}
		add("Back", "list", "")
		return chatui.Result{Action: picker}, nil
	}
	if name != "" {
		return chatui.Result{}, fmt.Errorf("unknown MCP server %q", name)
	}
	if !t.mcpManager.ReadOnly() {
		add("Add server", "add", "")
	}
	add("Reload configuration", "reload", "")
	return chatui.Result{Action: picker}, nil
}
