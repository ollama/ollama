package chat

import (
	"fmt"
	"slices"
	"strings"
	"unicode"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

type chatCompletion struct {
	value       string
	label       string
	description string
	directory   bool
}

const menuRows = 6

// menuLines opens under the box, so the box stays where it is.
func (m *composer) menuLines(s State, width, room int) []string {
	if room < 1 {
		return nil
	}
	completions := m.completions(s)
	if len(completions) == 0 {
		return nil
	}
	selected := clamp(m.complete, 0, len(completions)-1)
	start, end := completionWindow(len(completions), selected, min(menuRows, room))
	nameWidth := 0
	for _, c := range completions[start:end] {
		nameWidth = max(nameWidth, lipgloss.Width(c.label))
	}
	var lines []string
	for i, c := range completions[start:end] {
		style, mark := gray, "   "
		if start+i == selected && c.value != "" {
			style, mark = bold, "  ▸"
		}
		label := tui.TerminalText(c.label)
		pad := strings.Repeat(" ", nameWidth-lipgloss.Width(c.label)+4)
		description := ansi.Truncate(tui.TerminalText(c.description), max(0, width-nameWidth-10), "…")
		row := style.Render(mark+" "+label+pad) + gray.Render(description) // Under what's typed.
		lines = append(lines, ansi.Truncate(row, width, "…"))
	}
	if more := len(completions) - end; more > 0 && len(lines) < room {
		lines = append(lines, typed(false, gray.Render(fmt.Sprintf("%d more", more))))
	}
	return lines
}

func completionWindow(total, selected, limit int) (int, int) {
	if total <= 0 || limit <= 0 || limit >= total {
		return 0, total
	}
	selected = clamp(selected, 0, total-1)
	start := selected - limit + 1
	if start < 0 {
		start = 0
	}
	end := start + limit
	if end > total {
		end = total
		start = max(0, end-limit)
	}
	return start, end
}

func (m *composer) completions(s State) []chatCompletion {
	if completions := m.slashCompletions(s); len(completions) > 0 {
		return completions
	}
	if start, token, ok := activeSlashToken(m.input, m.normalizedInputCursor()); ok && start > 0 && token != "/" {
		if matches := s.skillCompletions(token); len(matches) > 0 {
			return matches
		}
	}
	return m.mentionCompletions(s.Dir)
}

func activeMentionToken(input []rune, cursor int) (int, string, bool) {
	cursor = clamp(cursor, 0, len(input))
	start := cursor
	for start > 0 && !unicode.IsSpace(input[start-1]) {
		start--
	}
	token := string(input[start:cursor])
	if !strings.HasPrefix(token, "@") {
		return 0, "", false
	}
	return start, token[1:], true
}

func (m *composer) moveCompletion(s State, delta int) bool {
	completions := m.completions(s)
	if len(completions) == 0 || !completionIsSelectable(completions) {
		return false
	}
	m.complete = (m.complete + delta) % len(completions)
	if m.complete < 0 {
		m.complete += len(completions)
	}
	return true
}

func (m *composer) applyCompletion(completions []chatCompletion) bool {
	if len(completions) == 0 || !completionIsSelectable(completions) {
		return false
	}
	m.resetPromptHistoryCursor()
	selected := completions[clamp(m.complete, 0, len(completions)-1)]
	cursor := m.normalizedInputCursor()
	input := string(m.input)
	if strings.HasPrefix(strings.TrimSpace(input), "/") && strings.HasPrefix(selected.value, "/") {
		m.input = []rune(selected.value)
		m.inputCursor = len(m.input)
		m.inputCursorSet = true
		m.complete = 0
		return true
	}

	start, token, ok := activeMentionToken(m.input, cursor)
	if !ok || token == selected.value {
		return false
	}
	completed := []rune("@" + selected.value)
	if !selected.directory && (cursor == len(m.input) || !unicode.IsSpace(m.input[cursor])) {
		completed = append(completed, ' ')
	}
	next := make([]rune, 0, len(m.input)-cursor+start+len(completed))
	next = append(next, m.input[:start]...)
	next = append(next, completed...)
	next = append(next, m.input[cursor:]...)
	m.input = next
	m.inputCursor = start + len(completed)
	if !selected.directory && m.inputCursor < len(m.input) && unicode.IsSpace(m.input[m.inputCursor]) {
		m.inputCursor++
	}
	m.inputCursorSet = true
	m.complete = 0
	return true
}

func completionIsSelectable(completions []chatCompletion) bool {
	return len(completions) > 0 && completions[0].value != ""
}

func activeSlashToken(input []rune, cursor int) (int, string, bool) {
	cursor = clamp(cursor, 0, len(input))
	start := cursor
	for start > 0 && !unicode.IsSpace(input[start-1]) {
		start--
	}
	token := string(input[start:cursor])
	if !strings.HasPrefix(token, "/") {
		return 0, "", false
	}
	return start, token, true
}

func (m *composer) applyTokenSlashCompletion(s State) bool {
	start, token, ok := activeSlashToken(m.input, m.normalizedInputCursor())
	if !ok {
		return false
	}
	matches := m.completions(s)
	if len(matches) == 0 || !completionIsSelectable(matches) {
		return false
	}
	selected := matches[clamp(m.complete, 0, len(matches)-1)]
	if strings.EqualFold(selected.value, token) {
		return false
	}
	cursor := m.normalizedInputCursor()
	next := make([]rune, 0, len(m.input)+len(selected.value))
	next = append(next, m.input[:start]...)
	next = append(next, []rune(selected.value)...)
	insertEnd := len(next)
	next = append(next, m.input[cursor:]...)
	m.input = next
	m.inputCursor = insertEnd
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

func (s State) slashNameCompletions(prefix string) []chatCompletion {
	var out []chatCompletion
	prefix = strings.ToLower(prefix)
	for _, c := range s.Commands {
		for _, name := range append([]string{c.Name}, c.Aliases...) {
			if prefix == "/" && name != c.Name {
				continue
			}
			if strings.HasPrefix(name, prefix) {
				out = append(out, chatCompletion{value: name, label: name, description: c.Description})
			}
		}
	}
	return out
}

func (s State) skillCompletions(prefix string) []chatCompletion {
	return slices.DeleteFunc(s.slashNameCompletions(prefix), func(c chatCompletion) bool {
		return !toModel(s.Commands.Resolve(c.value))
	})
}

func (m *composer) slashCompletions(s State) []chatCompletion {
	text := strings.TrimLeftFunc(string(m.input), unicode.IsSpace)
	if !strings.HasPrefix(text, "/") {
		return nil
	}
	cmd, _, args := strings.Cut(text, " ")
	if args {
		var out []chatCompletion
		for _, arg := range s.Commands.lookup(cmd).Arguments {
			name := cmd + " " + arg
			if strings.HasPrefix(name, text) {
				out = append(out, chatCompletion{label: name, value: name})
			}
		}
		return out
	}
	return s.slashNameCompletions(cmd)
}

func (m *composer) completeInput(s State) bool {
	start, token, slash := activeSlashToken(m.input, m.normalizedInputCursor())
	if slash && start > 0 {
		return m.applyTokenSlashCompletion(s)
	}
	if slash && s.Commands.lookup(token).Name != "" {
		return false
	}
	options := m.completions(s)
	if len(options) == 0 || options[clamp(m.complete, 0, len(options)-1)].value == string(m.input) {
		return false
	}
	return m.applyCompletion(options)
}
