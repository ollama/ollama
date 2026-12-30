package chat

import (
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/charmbracelet/x/ansi"
	coreagent "github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/internal/filedata"
)

const (
	pastedTextPlaceholderMinRunes = 1000
	pastedTextPlaceholderMinLines = 8
)

func normalizePromptHistory(prompts []string) []string {
	history := make([]string, 0, min(len(prompts), maxPromptHistory))
	for _, prompt := range prompts {
		prompt = strings.TrimSpace(prompt)
		if prompt == "" || coreagent.IsCompactionSummary(api.Message{Role: "user", Content: prompt}) {
			continue
		}
		history = append(history, prompt)
	}
	if len(history) > maxPromptHistory {
		history = history[len(history)-maxPromptHistory:]
	}
	return history
}

func (m *composer) addPromptHistory(prompt string) {
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return
	}
	m.promptHistory = append(m.promptHistory, prompt)
	if len(m.promptHistory) > maxPromptHistory {
		m.promptHistory = m.promptHistory[len(m.promptHistory)-maxPromptHistory:]
	}
	m.resetPromptHistoryCursor()
}

func (m *composer) movePromptHistory(delta int) bool {
	if delta < 0 && len(m.input) == 0 && len(m.dropped.input) > 0 {
		m.draft, m.dropped = m.dropped, draft{}
		m.inputCursor, m.inputCursorSet = len(m.input), true
		return true
	}
	if len(m.promptHistory) == 0 || delta == 0 {
		return false
	}
	if !m.promptActive {
		if delta > 0 {
			return false
		}
		m.promptDraft = m.draft
		m.promptCursor = len(m.promptHistory) - 1
		m.promptActive = true
	} else {
		m.promptCursor += delta
		if m.promptCursor >= len(m.promptHistory) {
			m.draft = m.promptDraft
			m.resetPromptHistoryCursor()
			m.complete = 0
			return true
		}
		if m.promptCursor < 0 {
			m.promptCursor = 0
		}
	}

	m.draft = draft{}
	input := m.promptHistory[m.promptCursor]
	if placeholder, ok := m.pastedTextPlaceholder(input); ok {
		input = placeholder
	}
	m.input = []rune(input)
	m.inputCursor = len(m.input)
	m.inputCursorSet = true
	m.complete = 0
	return true
}

func (m *composer) resetPromptHistoryCursor() {
	m.promptActive = false
	m.promptCursor = 0
	m.promptDraft = draft{}
}

func (m *composer) insertInputNewline() {
	m.insertInputRunes([]rune{'\n'})
}

func (m *composer) insertInputRunesFromKey(runes []rune, pasted, multimodal bool) error {
	if len(runes) == 0 {
		return nil
	}
	runes = normalizeInputRunes(runes) // Terminals paste line ends as CR.
	if multimodal && (pasted || len(runes) > 1) {
		if handled, err := m.insertInputFilePlaceholders(string(runes)); handled || err != nil {
			return err
		}
	}
	if pasted && m.insertPastedTextPlaceholder(string(runes)) {
		return nil
	}
	m.insertInputRunes(runes)
	return nil
}

func (m *composer) insertInputFilePlaceholders(input string) (bool, error) {
	cleaned, files, err := filedata.ExtractWithFiles(input)
	if err != nil || len(files) == 0 {
		return false, err
	}
	var parts []string
	if strings.TrimSpace(cleaned) != "" {
		if placeholder, ok := m.pastedTextPlaceholder(cleaned); ok {
			parts = append(parts, placeholder)
		} else {
			parts = append(parts, cleaned)
		}
	}
	for _, file := range files {
		parts = append(parts, m.hold(filedata.Kind(file.Path), file.Data))
	}
	m.insertInputRunes([]rune(strings.Join(parts, " ")))
	return true, nil
}

// hold keeps an attachment with the draft and returns the text that stands for it.
func (m *composer) hold(kind string, data api.ImageData) string {
	placeholder := m.nextInputAttachmentPlaceholder(kind)
	m.inputAttachments = append(m.inputAttachments, chatInputAttachment{placeholder: placeholder, kind: kind, data: data})
	return placeholder
}

func (m *composer) attach(kind string, data api.ImageData) {
	m.insertInputRunes([]rune(m.hold(kind, data)))
}

func (m *composer) insertPastedTextPlaceholder(input string) bool {
	placeholder, ok := m.pastedTextPlaceholder(input)
	if !ok {
		return false
	}
	m.insertInputRunes([]rune(placeholder))
	return true
}

func (m *composer) pastedTextPlaceholder(input string) (string, bool) {
	if !shouldCollapsePastedText(input) {
		return "", false
	}
	placeholder := m.nextInputPastedTextPlaceholder(input)
	m.inputPastedTexts = append(m.inputPastedTexts, chatInputPastedText{
		placeholder: placeholder,
		content:     input,
	})
	return placeholder, true
}

func shouldCollapsePastedText(input string) bool {
	trimmed := strings.TrimSpace(input)
	if trimmed == "" {
		return false
	}
	return len([]rune(trimmed)) >= pastedTextPlaceholderMinRunes || pastedTextLineCount(trimmed) >= pastedTextPlaceholderMinLines
}

func pastedTextLineCount(input string) int {
	if input == "" {
		return 0
	}
	return strings.Count(input, "\n") + 1
}

func (m *composer) insertInputRunes(runes []rune) {
	runes = normalizeInputRunes(runes)
	if len(runes) == 0 {
		return
	}
	m.resetPromptHistoryCursor()

	cursor := m.normalizedInputCursor()
	next := make([]rune, 0, len(m.input)+len(runes))
	next = append(next, m.input[:cursor]...)
	next = append(next, runes...)
	next = append(next, m.input[cursor:]...)
	m.input = next
	m.inputCursor = cursor + len(runes)
	m.inputCursorSet = true
	m.complete = 0
}

func normalizeInputRunes(runes []rune) []rune {
	for _, r := range runes {
		if r == '\r' {
			return normalizeInputRunesSlow(runes)
		}
	}
	return runes
}

func normalizeInputRunesSlow(runes []rune) []rune {
	out := make([]rune, 0, len(runes))
	for i := 0; i < len(runes); i++ {
		if runes[i] != '\r' {
			out = append(out, runes[i])
			continue
		}
		out = append(out, '\n')
		if i+1 < len(runes) && runes[i+1] == '\n' {
			i++
		}
	}
	return out
}

func (m *composer) deleteInputBackward() {
	cursor := m.normalizedInputCursor()
	if cursor <= 0 {
		return
	}
	start, end, ok := m.placeholderRangeForBackspace(cursor)
	if !ok {
		start, end = cursor-1, cursor
		// A letter, an accent or a vowel sign goes by itself, the way it was typed.
		if last := m.input[start]; !unicode.In(last, unicode.L, unicode.Mn, unicode.Mc, unicode.Join_Control) || unicode.Is(unicode.Variation_Selector, last) {
			start, _ = inputCharacter(m.input, start)
		}
	}
	m.deleteInputRange(start, end)
}

func (m *composer) deleteInputWordBackward() {
	cursor := m.normalizedInputCursor()
	if cursor <= 0 {
		return
	}
	start, end, ok := m.placeholderRangeForWordDelete(cursor)
	if !ok {
		start, end = previousInputWordStart(m.input, cursor), cursor
	}
	m.deleteInputRange(start, end)
}

func (m *composer) deleteInputForward() {
	cursor := m.normalizedInputCursor()
	if cursor >= len(m.input) {
		return
	}
	start, end, ok := m.placeholderRangeForForwardDelete(cursor)
	if !ok {
		start = cursor
		_, end = inputCharacter(m.input, cursor)
	}
	m.deleteInputRange(start, end)
}

func (m *composer) deleteInputWordForward() {
	start := m.normalizedInputCursor()
	end := start
	for end < len(m.input) && unicode.IsSpace(m.input[end]) {
		end++
	}
	if _, after, ok := m.placeholderRangeForForwardDelete(end); ok {
		end = after
	} else {
		for end < len(m.input) && !unicode.IsSpace(m.input[end]) {
			end++
		}
	}
	m.deleteInputRange(start, end)
}

func (m *composer) deleteInputRange(start, end int) {
	start = clamp(start, 0, len(m.input))
	end = clamp(end, start, len(m.input))
	m.input = append(slices.Clone(m.input[:start]), m.input[end:]...)
	m.inputCursor = start
	if at, after := inputCharacter(m.input, start); at < start {
		m.inputCursor = after // The text on both sides joined into one character.
	}
	m.inputCursorSet = true
	m.complete = 0
	m.syncInputPlaceholders()
}

func (m *composer) placeholderRangeForBackspace(cursor int) (int, int, bool) {
	cursor = clamp(cursor, 0, len(m.input))
	input := string(m.input)
	for _, placeholder := range m.inputPlaceholders() {
		if placeholder == "" {
			continue
		}
		start, end, ok := inputPlaceholderRuneRange(input, placeholder)
		if ok && cursor > start && cursor <= end {
			return start, end, true
		}
	}
	return 0, 0, false
}

func (m *composer) placeholderRangeForForwardDelete(cursor int) (int, int, bool) {
	cursor = clamp(cursor, 0, len(m.input))
	input := string(m.input)
	for _, placeholder := range m.inputPlaceholders() {
		if placeholder == "" {
			continue
		}
		start, end, ok := inputPlaceholderRuneRange(input, placeholder)
		if ok && cursor >= start && cursor < end {
			return start, end, true
		}
	}
	return 0, 0, false
}

func (m *composer) placeholderRangeForWordDelete(cursor int) (int, int, bool) {
	cursor = clamp(cursor, 0, len(m.input))
	end := cursor
	for end > 0 && unicode.IsSpace(m.input[end-1]) {
		end--
	}
	input := string(m.input)
	for _, placeholder := range m.inputPlaceholders() {
		if placeholder == "" {
			continue
		}
		start, placeholderEnd, ok := inputPlaceholderRuneRange(input, placeholder)
		if ok && end > start && end <= placeholderEnd {
			return start, cursor, true
		}
	}
	return 0, 0, false
}

func (m *composer) inputPlaceholders() []string {
	placeholders := make([]string, 0, len(m.inputAttachments)+len(m.inputPastedTexts))
	for _, attachment := range m.inputAttachments {
		placeholders = append(placeholders, attachment.placeholder)
	}
	for _, pastedText := range m.inputPastedTexts {
		placeholders = append(placeholders, pastedText.placeholder)
	}
	return placeholders
}

func inputPlaceholderRuneRange(input, placeholder string) (int, int, bool) {
	byteStart := strings.Index(input, placeholder)
	if byteStart < 0 {
		return 0, 0, false
	}
	start := len([]rune(input[:byteStart]))
	end := start + len([]rune(placeholder))
	return start, end, true
}

func previousInputWordStart(input []rune, cursor int) int {
	end := clamp(cursor, 0, len(input))
	for end > 0 && unicode.IsSpace(input[end-1]) {
		end--
	}
	start := end
	for start > 0 && !unicode.IsSpace(input[start-1]) {
		start--
	}
	return start
}

func (m *composer) syncInputPlaceholders() {
	m.inputAttachments = m.activeInputAttachmentsFor(string(m.input))
	m.inputPastedTexts = m.activeInputPastedTextsFor(string(m.input))
}

func (m *composer) activeInputAttachmentsFor(input string) []chatInputAttachment {
	if len(m.inputAttachments) == 0 {
		return nil
	}
	active := make([]chatInputAttachment, 0, len(m.inputAttachments))
	for _, attachment := range m.inputAttachments {
		if strings.Contains(input, attachment.placeholder) {
			active = append(active, attachment)
		}
	}
	return active
}

type chatInputPastedText struct {
	placeholder string
	content     string
}

func (m *composer) activeInputPastedTextsFor(input string) []chatInputPastedText {
	if len(m.inputPastedTexts) == 0 {
		return nil
	}
	active := make([]chatInputPastedText, 0, len(m.inputPastedTexts))
	for _, pastedText := range m.inputPastedTexts {
		if strings.Contains(input, pastedText.placeholder) {
			active = append(active, pastedText)
		}
	}
	return active
}

func (m *composer) expandPastedTextPlaceholders(input string) string {
	for _, pastedText := range m.activeInputPastedTextsFor(input) {
		input = strings.ReplaceAll(input, pastedText.placeholder, pastedText.content)
	}
	return input
}

func (m *composer) nextInputPastedTextPlaceholder(content string) string {
	m.pastedTextID++
	return fmt.Sprintf("[Pasted text #%d +%d lines]", m.pastedTextID, pastedTextLineCount(strings.TrimSpace(content)))
}

func (m *composer) nextInputAttachmentPlaceholder(kind string) string {
	label := inputAttachmentLabel(kind)
	switch kind {
	case "audio":
		m.audioID++
		return fmt.Sprintf("[%s #%d]", label, m.audioID)
	default:
		m.imageID++
		return fmt.Sprintf("[%s #%d]", label, m.imageID)
	}
}

func inputAttachmentLabel(kind string) string {
	switch kind {
	case "audio":
		return "Audio"
	default:
		return "Image"
	}
}

func (m *composer) moveInputCursorHorizontal(delta int) bool {
	if delta == 0 {
		return false
	}
	cursor := m.normalizedInputCursor()
	if delta < 0 {
		cursor, _ = inputCharacter(m.input, max(0, cursor-1))
	} else {
		_, cursor = inputCharacter(m.input, cursor)
	}
	if cursor == m.normalizedInputCursor() {
		return false
	}
	m.inputCursor = cursor
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

func (m *composer) moveInputCursorToLineStart() bool {
	cursor := m.normalizedInputCursor()
	start, _ := inputLineBounds(m.input, cursor)
	if start == cursor {
		return false
	}
	m.inputCursor = start
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

func (m *composer) moveInputCursorToLineEnd() bool {
	cursor := m.normalizedInputCursor()
	_, end := inputLineBounds(m.input, cursor)
	if end == cursor {
		return false
	}
	m.inputCursor = end
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

func (m *composer) moveInputCursorWord(delta int) bool {
	if delta == 0 || len(m.input) == 0 {
		return false
	}
	cursor := m.normalizedInputCursor()
	target := cursor
	if delta < 0 {
		for target > 0 && unicode.IsSpace(m.input[target-1]) {
			target--
		}
		for target > 0 && !unicode.IsSpace(m.input[target-1]) {
			target--
		}
	} else {
		for target < len(m.input) && !unicode.IsSpace(m.input[target]) {
			target++
		}
		for target < len(m.input) && unicode.IsSpace(m.input[target]) {
			target++
		}
	}
	if target == cursor {
		return false
	}
	m.inputCursor = target
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

func (m *composer) handleInputAltRunes(runes []rune) bool {
	if len(runes) != 1 {
		return false
	}
	switch runes[0] {
	case 'b', 'B':
		m.moveInputCursorWord(-1)
		return true
	case 'f', 'F':
		m.moveInputCursorWord(1)
		return true
	case 'd', 'D':
		m.deleteInputWordForward()
		return true
	default:
		return false
	}
}

// moveInputCursorVertical goes by the rows on screen, so it works inside a long
// line too.
func (m *composer) moveInputCursorVertical(delta int) bool {
	cursor, rows := m.normalizedInputCursor(), inputRows(m.input, m.width)
	at := 0
	for i, row := range rows {
		if row.start <= cursor {
			at = i
		}
	}
	to := at + delta
	if delta == 0 || to < 0 || to >= len(rows) {
		return false
	}
	column := ansi.StringWidth(strings.ReplaceAll(string(m.input[rows[at].start:cursor]), "\t", "    "))
	target, end := rows[to].start, rows[to].end
	// The cursor at a hard break belongs to the next row.
	hard := to+1 < len(rows) && rows[to+1].start == end
	for text := string(m.input[target:end]); text != ""; {
		cluster, rest, cells, _ := ansi.FirstGraphemeCluster(text, -1)
		if cluster == "\t" {
			cells = 4
		}
		if cells > column || hard && rest == "" {
			break
		}
		column -= cells
		target += utf8.RuneCountInString(cluster)
		text = rest
	}
	m.inputCursor = target
	m.inputCursorSet = true
	m.resetPromptHistoryCursor()
	m.complete = 0
	return true
}

type inputRow struct{ start, end int }

func inputRows(input []rune, width int) (rows []inputRow) {
	at := 0
	for line := range strings.SplitSeq(string(input), "\n") {
		end := at + utf8.RuneCountInString(line)
		if width <= 0 || len(line) <= width && !strings.ContainsRune(line, '\t') {
			rows = append(rows, inputRow{at, end})
		} else {
			wrapRanges(appendMarkdownRunes(nil, line, 0), width, false, func(start, end, _ int) {
				rows = append(rows, inputRow{at + start, at + end})
			})
		}
		at = end + 1
	}
	return rows
}

// inputCharacter is where the character at a place starts and ends. It can take several runes,
// such as an emoji with a skin tone or a letter with an accent.
func inputCharacter(input []rune, at int) (int, int) {
	start, lineEnd := inputLineBounds(input, at)
	for text := string(input[start:lineEnd]); text != ""; {
		cluster, rest, _, _ := ansi.FirstGraphemeCluster(text, -1)
		end := start + utf8.RuneCountInString(cluster)
		if at < end {
			return start, end
		}
		start, text = end, rest
	}
	return at, min(at+1, len(input))
}

func inputLineBounds(input []rune, cursor int) (int, int) {
	cursor = clamp(cursor, 0, len(input))
	start := cursor
	for start > 0 && input[start-1] != '\n' {
		start--
	}
	end := cursor
	for end < len(input) && input[end] != '\n' {
		end++
	}
	return start, end
}

func (m *composer) normalizedInputCursor() int {
	if !m.inputCursorSet {
		return len(m.input)
	}
	return clamp(m.inputCursor, 0, len(m.input))
}
