package cmd

import (
	"context"
	"fmt"
	"strings"

	"github.com/ollama/ollama/agent"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
)

type taskCommand struct {
	name, description  string
	aliases, arguments []string
	picker             func(string) (chatui.Picker, error)
	pickerArg          string
	local              chatui.LocalCommand
	apply              func(*chatui.State, string) bool
	run                func(context.Context, string, string) (chatui.Reply, error)
}

var (
	showFields = []string{"info", "license", "modelfile", "parameters", "system", "template", "prompt", "privacy"}
	showHelp   = "/show " + strings.Join(showFields, " | ")
)

func (t *taskSession) commands() []taskCommand {
	return []taskCommand{
		{name: "/help", aliases: []string{"/?"}, description: "Show commands", run: t.commandHelp},
		{name: "/model", description: "Switch models and keep the conversation", picker: t.modelPicker, run: t.commandModel},
		{name: "/local", description: "Choose a local model", picker: t.modelPicker, run: t.commandModel},
		{name: "/cloud", description: "Choose a cloud model", picker: t.modelPicker, run: t.commandModel},
		{
			name: "/reviewer", description: "Set permissions or choose a reviewer", run: t.commandReviewer, apply: applyApprovalMode,
			arguments: []string{"model", "ask", "auto", "full", "default"},
			picker:    t.reviewerPicker, pickerArg: "model",
		},
		{name: "/clear", aliases: []string{"/new"}, description: "Clear this conversation", run: t.commandClear},
		{name: "/compact", description: "Summarize older messages", run: t.commandCompact},
		{name: "/think", description: "Set thinking mode", picker: t.thinkPicker, run: t.commandThink},
		{name: "/tools", description: "Toggle tools", arguments: []string{"on", "off"}, run: t.commandTools},
		{name: "/system", description: "Show or toggle the built-in prompt", arguments: []string{"on", "off"}, run: t.commandSystem},
		{name: "/prompt", description: "Inspect the request and tools", run: t.commandPrompt},
		{name: "/copy", description: "Copy the last answer", local: chatui.CopyAnswer},
		{name: "/save", description: "Save this conversation as a model", run: t.commandSave},
		{name: "/load", description: "Load a saved conversation", picker: t.modelPicker, run: t.commandModel},
		{name: "/list", description: "List models", run: t.commandList},
		{name: "/show", description: "Show model details", arguments: showFields, run: t.commandShow},
		{
			name: "/set", description: "Change settings", run: t.commandSet, apply: applyDisplaySetting,
			arguments: []string{
				"system", "parameter", "format json", "noformat", "verbose", "quiet",
				"history", "nohistory", "wordwrap", "nowordwrap", "think", "nothink", "tools on", "tools off",
			},
		},
		{name: "/skills", description: "List or import skills", arguments: []string{"import codex", "import claude"}, run: t.commandSkills},
		{name: "/web", description: "Manage web tools", arguments: []string{"on", "off"}, run: t.commandWeb},
		{name: "/hotkeys", description: "Show keyboard shortcuts", run: t.commandHotkeys},
		{name: "/bye", aliases: []string{"/exit", "/quit"}, description: "Exit Ollama", local: chatui.Quit},
	}
}

func applyApprovalMode(s *chatui.State, arg string) bool {
	if s.Permissions == nil {
		return false
	}
	switch arg {
	case "ask":
		s.Permissions.SetMode(agent.ApprovalModeReview)
	case "auto":
		s.Permissions.SetMode(agent.ApprovalModeAuto)
	case "full":
		s.Permissions.SetMode(agent.ApprovalModeFull)
	default:
		return false
	}
	return true
}

func applyDisplaySetting(s *chatui.State, arg string) bool {
	switch arg {
	case "verbose", "quiet":
		s.Verbose = arg == "verbose"
	case "history", "nohistory":
		s.History = arg == "history"
	case "wordwrap", "nowordwrap":
		s.WordWrap = arg == "wordwrap"
	default:
		return false
	}
	return true
}

func (c taskCommand) pickerCommand(name string) string {
	if c.picker == nil {
		return ""
	}
	if c.pickerArg == "" {
		return name
	}
	return name + " " + c.pickerArg
}

func (t *taskSession) commandMetadata() []chatui.Command {
	commands := t.commands()
	out := make([]chatui.Command, 0, len(commands))
	for _, c := range commands {
		item := chatui.Command{Name: c.name, Description: c.description, Arguments: c.arguments, Local: c.local, Picker: c.pickerCommand(c.name), Apply: c.apply}
		out = append(out, item)
		for _, alias := range c.aliases {
			item.Name = alias
			item.Picker = c.pickerCommand(alias)
			out = append(out, item)
		}
	}
	return out
}

func (t *taskSession) commandHelp(_ context.Context, _, arg string) (chatui.Reply, error) {
	switch strings.TrimPrefix(arg, "/") {
	case "set":
		text, err := t.set("")
		return chatui.Reply{Text: text}, err
	case "show":
		return chatui.Reply{Text: showHelp}, nil
	case "shortcuts", "shortcut":
		return chatui.Reply{Text: hotkeys}, nil
	}
	var b strings.Builder
	for _, c := range t.commands() {
		names := strings.Join(append([]string{c.name}, c.aliases...), " ")
		fmt.Fprintf(&b, "%-18s  %s\n", names, c.description)
	}
	return chatui.Reply{Text: strings.TrimSuffix(b.String(), "\n")}, nil
}

func (t *taskSession) commandHotkeys(context.Context, string, string) (chatui.Reply, error) {
	return chatui.Reply{Text: hotkeys}, nil
}

func (t *taskSession) commandShow(_ context.Context, _, arg string) (chatui.Reply, error) {
	text, err := t.show(arg)
	return chatui.Reply{Text: text}, err
}

func (t *taskSession) commandSet(_ context.Context, _, arg string) (chatui.Reply, error) {
	text, err := t.set(arg)
	return chatui.Reply{Text: text}, err
}
