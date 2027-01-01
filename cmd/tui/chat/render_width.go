package chat

import (
	"math"
	"strings"
	"unicode/utf8"

	"github.com/mattn/go-runewidth"
)

func truncateRunes(value string, limit int) string {
	runes := []rune(value)
	if len(runes) <= limit {
		return value
	}
	return string(runes[:limit]) + "..."
}

func wrapChatText(text string, width int) []string { return rowTexts(wrapRows(text, width)) }

// wrapRows wraps plain text, and tells where each row ends in it.
func wrapRows(text string, width int) (rows []rowAt) {
	at := 0
	for line := range strings.SplitAfterSeq(text, "\n") {
		if row := strings.TrimRight(line, "\r\n"); len(row) <= width && !strings.ContainsRune(row, '\t') {
			rows = append(rows, rowAt{text: row, end: at + len(row)})
		} else {
			var runes []markdownInlineRune
			for i, r := range row {
				runes = append(runes, markdownInlineRune{r: r, at: at + i})
			}
			rows = append(rows, markdownRenderer{}.wrapRunes(runes, at+len(row), math.MaxInt, width)...)
		}
		at += len(line)
	}
	return rows
}

func chatDisplayWidthCut(line string, width int) int {
	hardCut := 0
	currentWidth := 0
	spaceCut := 0
	spaceWidth := 0
	for i := 0; i < len(line); {
		r, size := utf8.DecodeRuneInString(line[i:])
		nextWidth := currentWidth + runewidth.RuneWidth(r)
		if nextWidth > width {
			break
		}
		currentWidth = nextWidth
		hardCut = i + size
		if (r == ' ' || r == '\t') && currentWidth > width/2 {
			spaceCut = i
			spaceWidth = currentWidth
		}
		i += size
	}
	if hardCut == len(line) {
		return hardCut
	}
	if spaceCut > 0 && spaceWidth > 0 {
		return spaceCut
	}
	if hardCut > 0 {
		return hardCut
	}
	_, size := utf8.DecodeRuneInString(line)
	return size
}
