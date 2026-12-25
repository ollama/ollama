package chat

import (
	"slices"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

// What the person writes to the model sits on a gray band across the terminal.
// Everything else lines up with the words on it.
const gutter = 2

// bandEnd closes a band. Bubble Tea clears the rest of every row after it, which
// would cut the band short, so inlineOutput takes that out.
const bandEnd = "\x1b[0;0m"

// banded puts whole rows on the band. A terminal without grays gets a caret
// instead.
func banded(rows []string) []string {
	if !hasGrays() {
		rows = hang(rows)
		rows[0] = "> " + strings.TrimPrefix(rows[0], "  ")
		return rows
	}
	out := make([]string, len(rows))
	for i, row := range rows {
		out[i] = onColor(band, strings.Repeat(" ", gutter)+row) + ansi.EraseLineRight + bandEnd
	}
	return out
}

func hasGrays() bool { return lipgloss.ColorProfile() <= termenv.ANSI256 }

const halfBlock = "▄"

// messageBand adds half a row above and below the words of a sent message. Both
// edges are the lower block in italics, the only one that fills its row to the
// bottom in Terminal. The prompt uses whole rows: it is drawn again at every key,
// and a line was seen there where the halves met.
func messageBand(rows []string, width int) []string {
	rows = banded(rows)
	if !hasGrays() {
		return rows
	}
	half := lipgloss.NewStyle().Foreground(band).Italic(true)
	blocks := strings.Repeat(halfBlock, width+1) // The layout leaves out the last column.
	return slices.Concat([]string{half.Render(blocks)}, rows, []string{half.Reverse(true).Render(blocks)})
}

// onColor puts a row on a background, which its own colors don't end.
func onColor(bg lipgloss.TerminalColor, row string) string {
	const reset = "\x1b[0m"
	open, _, _ := strings.Cut(lipgloss.NewStyle().Foreground(bandText).Background(bg).Render(" "), " ")
	return open + strings.ReplaceAll(row, reset, reset+open)
}

func prompted(text string, width int) string {
	return strings.Join(messageBand(wrapChatText(text, width-gutter), width), "\n")
}
