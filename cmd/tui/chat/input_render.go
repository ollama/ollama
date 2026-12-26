package chat

import (
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

const (
	inputCursorGlyph     = "█"
	inputCursorMarker    = "\x00"
	maxInputBoxBodyLines = 12
)

func inputWithCursor(input []rune, cursor int) string {
	cursor = clamp(cursor, 0, len(input))
	next := make([]rune, 0, len(input)+1)
	next = append(next, input[:cursor]...)
	next = append(next, []rune(inputCursorMarker)...)
	next = append(next, input[cursor:]...)
	return string(next)
}

// renderInputBoxLines draws the rows of a long prompt from top, moved just enough
// to show the cursor, and returns where they start now. The hint is what an empty
// prompt says.
func renderInputBoxLines(input, hint string, cursor int, width, maxBodyLines, top int) ([]string, int) {
	if width < 12 {
		width = 12
	}
	if maxBodyLines < 1 {
		maxBodyLines = 1
	}

	if cursor >= 0 {
		input = inputWithCursor([]rune(input), cursor)
	}
	raw := wrapChatText(input, width-gutter)
	if len(raw) == 0 {
		raw = []string{""}
	}
	at := max(0, slices.IndexFunc(raw, func(row string) bool { return strings.Contains(row, inputCursorMarker) }))
	top = clamp(top, at-maxBodyLines+1, at)
	top = clamp(top, 0, max(0, len(raw)-maxBodyLines))
	var lines []string
	if input == inputCursorMarker && hint != "" {
		hint = ansi.Truncate(hint, width-gutter-1, "…")
		raw = nil
		lines = []string{renderInputCursorCell(hint[:1]) + gray.Render(hint[1:])}
	}
	for _, line := range raw[min(top, len(raw)):min(len(raw), top+maxBodyLines)] {
		lines = append(lines, renderInputTextWithCursor(line))
	}
	if hasGrays() {
		lines = slices.Concat([]string{""}, lines, []string{""})
	}
	return banded(lines), top
}

func renderInputTextWithCursor(line string) string {
	return renderInputTextWithCursorStyle(line, chatUserStyle)
}

func renderInputTextWithCursorStyle(line string, style lipgloss.Style) string {
	before, after, ok := strings.Cut(line, inputCursorMarker)
	if !ok {
		return style.Render(line)
	}
	cell, rest := inputCursorCell(after)
	return style.Render(before) + renderInputCursorCell(cell) + style.Render(rest)
}

func inputCursorCell(after string) (string, string) {
	if after == "" {
		return "", ""
	}
	r, size := utf8.DecodeRuneInString(after)
	if r == '\n' {
		return "", after
	}
	return after[:size], after[size:]
}

func renderInputCursorCell(cell string) string {
	if cell == "" {
		return chatBlankCursorStyle.Render(inputCursorGlyph)
	}
	return chatCursorStyle.Render(cell)
}

func padRenderedLine(line string, width int) string {
	if width <= 0 {
		return line
	}
	if renderedWidth := lipgloss.Width(line); renderedWidth < width {
		return line + strings.Repeat(" ", width-renderedWidth)
	}
	return line
}
