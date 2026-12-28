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

// bandEnd closes a band. The screen doesn't clear the rest of a row that ends with
// it, or the band would be cut short.
const bandEnd = "\x1b[0;0m"

func isBand(row string) bool { return strings.HasSuffix(row, bandEnd) }

// solid turns the empty rest of a band into spaces. Ghostty wraps its color like text, so
// this way it's known how much there is.
func solid(rows []string, width int) []string {
	rows = slices.Clone(rows)
	for i, row := range rows {
		if isBand(row) {
			rows[i] = strings.Replace(row, ansi.EraseLineRight, strings.Repeat(" ", max(0, width-ansi.StringWidth(row))), 1)
		}
	}
	return rows
}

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

// userBlock is a message on its band. A part of one has no top.
func userBlock(text string) block {
	return block{edge: true, lay: func(width, from int) []rowAt {
		if from > 0 && (text[from] == ' ' || text[from] == '\n') { // as at the end of any row
			from++
		}
		rows := wrapRows(text[from:], width-gutter)
		band := messageBand(rowTexts(rows), width)
		if len(band) > len(rows) { // It has a row above and one below.
			rows = slices.Concat(rows[:1], rows, rows[len(rows)-1:])
		}
		for i := range rows {
			rows[i] = rowAt{text: band[i], end: rows[i].end + from}
		}
		switch {
		case from == 0:
		case hasGrays():
			return rows[1:]
		default:
			rows[0].text = hang([]string{strings.TrimPrefix(rows[0].text, "> ")})[0]
		}
		return rows
	}}
}
