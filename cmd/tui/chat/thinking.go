package chat

import (
	"slices"
	"strings"

	"github.com/ollama/ollama/cmd/tui"
)

// ThinkingLevel sets how much the model thinks. Without arg it lets the person choose. The usual
// level is the one the model has by itself, if that's known.
func ThinkingLevel(name, arg string, levels []string, usual string) Invocation {
	return Local{Run: func(s Snapshot) Result {
		if len(levels) == 0 {
			return Result{Action: Notice(tui.TerminalText(s.Model) + " doesn’t support thinking.")}
		}
		if arg != "" {
			level := levelName(arg, levels)
			if level != "auto" && !slices.Contains(levels, level) {
				return Result{Action: Notice("No such level. Use " + strings.Join(levels, ", ") + ".")}
			}
			return Result{Action: NextEffort(level)}
		}
		pick := Picker{Command: name, Title: "Thinking level"}
		current := levelName(s.Effort, levels)
		if current == "auto" {
			current = usual
		}
		for _, level := range levels {
			item := tui.SelectItem{Name: level, Value: level}
			if level == usual {
				item.Name += " (default)"
			}
			if level == current {
				pick.Current = item.Name
			}
			pick.Items = append(pick.Items, item)
		}
		return Result{Action: pick}
	}}
}

// showThinking shows thinking in the conversation, or only in the reader.
func showThinking(s Snapshot, on bool) ReplyAction {
	if s.SuppressThinking {
		return Notice("Thinking is hidden by --hidethinking.")
	}
	s.HideThinking = !on
	if on {
		return DisplayChange{s.Preferences, "Thinking shown."}
	}
	return DisplayChange{s.Preferences, "Thinking hidden."}
}

// levelName is what a level is called in the list.
func levelName(level string, levels []string) string {
	if slices.Contains(levels, level) {
		return level
	}
	switch level {
	case "", "default":
		return "auto"
	case "true":
		return "on"
	case "false", "none":
		return "off"
	}
	return level
}
