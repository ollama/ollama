package chat

import (
	"slices"

	"github.com/ollama/ollama/cmd/tui"
)

func ThinkingSettings(name, arg string, options []string) Invocation {
	return Local{Run: func(s Snapshot) Result {
		if arg == "" {
			show, toggle := "on", "hide"
			switch {
			case s.SuppressThinking:
				show, toggle = "locked off", "show"
			case s.HideThinking:
				show, toggle = "off", "show"
			}
			items := []tui.SelectItem{{Name: "Show thinking · " + show, Value: toggle}}
			current := normalizeEffort(s.Effort, options)
			for _, effort := range options {
				if effort == "show" || effort == "hide" {
					continue
				}
				item := tui.SelectItem{Name: "Model effort · " + effort, Value: effort}
				if effort == current {
					item.Name += " (current)"
				}
				items = append(items, item)
			}
			return Result{Action: Picker{Command: name, Title: "Thinking mode", Items: items}}
		}
		switch arg {
		case "show", "hide":
			if s.SuppressThinking {
				return Result{Action: Notice("Thinking hidden by --hidethinking")}
			}
			s.HideThinking = arg == "hide"
			notice := "Thinking shown"
			if s.HideThinking {
				notice = "Thinking hidden"
			}
			return Result{Action: DisplayChange{s.Preferences, notice}}
		}
		effort := normalizeEffort(arg, options)
		if !slices.Contains(options, effort) {
			return Result{Action: Notice("Unsupported thinking effort for " + tui.TerminalText(s.Model))}
		}
		return Result{Action: NextEffort(effort)}
	}}
}

func normalizeEffort(value string, options []string) string {
	if slices.Contains(options, value) {
		return value
	}
	switch value {
	case "", "default":
		return "auto"
	case "on":
		return "true"
	case "off":
		return "false"
	case "true":
		return "on"
	case "false":
		return "off"
	}
	return value
}
