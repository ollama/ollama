package chat

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"

	"github.com/charmbracelet/lipgloss"
	"github.com/ollama/ollama/cmd/tui"
)

type chatCompletion struct {
	value       string
	label       string
	description string
	directory   bool
}

func (m *composer) completionLines(s State, l layout) []string {
	return renderCompletions(m.completions(s), m.complete, l.width, max(1, l.height-5))
}

func renderCompletions(completions []chatCompletion, selected, width, limit int) []string {
	if len(completions) == 0 {
		return nil
	}
	selected = clamp(selected, 0, len(completions)-1)
	start, end := completionWindow(len(completions), selected, min(6, limit))
	completions = completions[start:end]

	nameWidth := 0
	for _, completion := range completions {
		nameWidth = max(nameWidth, lipgloss.Width(completion.label))
	}

	lines := make([]string, 0, len(completions))
	for i, completion := range completions {
		marker := "  "
		if start+i == selected {
			marker = "› "
		}
		name := chatCommandNameStyle.Render(tui.TerminalText(completion.label))
		padding := strings.Repeat(" ", max(1, nameWidth-lipgloss.Width(completion.label)+2))
		line := marker + name + padding + chatMetaStyle.Render(tui.TerminalText(completion.description))
		lines = append(lines, truncateRenderedLine(line, width))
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
	if start, token, ok := activeSlashToken(m.input, m.normalizedInputCursor()); ok && start > 0 {
		if matches := s.slashNameCompletions(token); len(matches) > 0 {
			return matches
		}
	}
	return m.mentionCompletions(s.Dir)
}

func (m *composer) mentionCompletions(workingDir string) []chatCompletion {
	_, query, ok := activeMentionToken(m.input, m.normalizedInputCursor())
	if !ok {
		return nil
	}

	if strings.TrimSpace(workingDir) == "" {
		var err error
		workingDir, err = os.Getwd()
		if err != nil {
			return []chatCompletion{{label: "No working directory"}}
		}
	}

	dirPart, prefix := splitMentionQuery(query)
	root, err := os.OpenRoot(workingDir)
	if err != nil {
		return nil
	}
	defer root.Close()
	dir, err := root.Open(filepath.Clean(dirPart))
	if err != nil {
		return nil
	}
	defer dir.Close()
	entries, err := dir.ReadDir(-1)
	if err != nil {
		return []chatCompletion{{label: "No matching files"}}
	}
	sort.SliceStable(entries, func(i, j int) bool {
		if entries[i].IsDir() != entries[j].IsDir() {
			return entries[i].IsDir()
		}
		return strings.ToLower(entries[i].Name()) < strings.ToLower(entries[j].Name())
	})

	includeHidden := strings.HasPrefix(prefix, ".")
	completions := make([]chatCompletion, 0, 8)
	for _, entry := range entries {
		name := entry.Name()
		if !includeHidden && strings.HasPrefix(name, ".") {
			continue
		}
		if !strings.HasPrefix(strings.ToLower(name), strings.ToLower(prefix)) {
			continue
		}
		value := filepath.ToSlash(filepath.Join(dirPart, name))
		label := "@" + value
		description := "file"
		if entry.IsDir() {
			value += "/"
			label += "/"
			description = "directory"
		}
		completions = append(completions, chatCompletion{
			value:       value,
			label:       label,
			description: description,
			directory:   entry.IsDir(),
		})
		if len(completions) >= 8 {
			break
		}
	}
	if len(completions) == 0 {
		return []chatCompletion{{label: "No matching files"}}
	}
	return completions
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

func splitMentionQuery(query string) (string, string) {
	query = filepath.ToSlash(query)
	index := strings.LastIndex(query, "/")
	if index < 0 {
		return ".", query
	}
	return query[:index+1], query[index+1:]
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

	start, _, ok := activeMentionToken(m.input, cursor)
	if !ok {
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
	matches := s.slashNameCompletions(token)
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

// LocalCommand handles actions that need the terminal or the visible transcript.
type LocalCommand uint8

const (
	CopyAnswer LocalCommand = iota + 1
	Quit
)

type Command struct {
	Name, Description string
	Arguments         []string
	Local             LocalCommand
	Picker            string // Exact invocation that opens a selector without a progress message.
	// Apply handles UI-only arguments on the event loop, including during a turn.
	Apply func(*State, string) bool
}

func (s State) command(name string) Command {
	for _, c := range s.Commands {
		if c.Name == name {
			return c
		}
	}
	return Command{}
}

func (s State) opensPicker(text string) bool {
	if !strings.HasPrefix(text, "/") {
		return false
	}
	fields := strings.Fields(text)
	return len(fields) <= 2 && s.command(fields[0]).Picker == strings.Join(fields, " ")
}

func (s State) slashNameCompletions(prefix string) []chatCompletion {
	var out []chatCompletion
	prefix = strings.ToLower(prefix)
	for _, c := range s.Commands {
		if strings.HasPrefix(c.Name, prefix) {
			out = append(out, chatCompletion{value: c.Name, label: c.Name, description: c.Description})
		}
	}
	return out
}

func (m *composer) slashCompletions(s State) []chatCompletion {
	text := strings.TrimLeftFunc(string(m.input), unicode.IsSpace)
	if !strings.HasPrefix(text, "/") {
		return nil
	}
	cmd, _, args := strings.Cut(text, " ")
	if args {
		var out []chatCompletion
		for _, arg := range s.command(cmd).Arguments {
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
	if slash && s.command(token).Name != "" {
		return false
	}
	options := m.completions(s)
	if len(options) == 0 || options[clamp(m.complete, 0, len(options)-1)].value == string(m.input) {
		return false
	}
	return m.applyCompletion(options)
}
