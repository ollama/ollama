package chat

import (
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
)

// Text uses up to 90 columns, unless /set width says otherwise. Longer rows are hard to
// read, and this way most windows can change size without moving a word.
const (
	defaultWidth = 90
	FullWidth    = math.MaxInt // however wide the window is
)

func hasGrays() bool { return lipgloss.ColorProfile() <= termenv.ANSI256 }

// onColor puts a row on a background, which its own colors don't end.
func onColor(bg lipgloss.TerminalColor, row string) string {
	const reset = "\x1b[0m"
	open, _, _ := strings.Cut(lipgloss.NewStyle().Foreground(bandText).Background(bg).Render(" "), " ")
	return open + strings.ReplaceAll(row, reset, reset+open) + reset
}

// userBlock is what was sent, where it was typed.
func userBlock(text string) block {
	return block{lay: func(width, from int) []rowAt {
		if from > 0 && (text[from] == ' ' || text[from] == '\n') { // as at the end of any row
			from++
		}
		rows := wrapRows(text[from:], width-len(prompt))
		for i, row := range rows {
			line := strings.TrimRight(typed(from+i == 0, row.text), " ")
			rows[i] = rowAt{text: gray.Render(line), end: row.end + from}
		}
		return rows
	}}
}
