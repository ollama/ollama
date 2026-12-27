package chat

import (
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

func wrapChatText(text string, width int) []string {
	return wrapPlainText(text, width, false)
}

func wrapPlainText(text string, width int, scrollback bool) []string {
	var out []string
	for line := range strings.SplitSeq(text, "\n") {
		line = strings.TrimRight(line, "\r")
		if len(line) <= width && !strings.ContainsRune(line, '\t') {
			out = append(out, line)
			continue
		}
		runes := appendMarkdownRunes(nil, line, 0)
		out = append(out, wrapInlineRunes(runes, width, scrollback)...)
	}
	return out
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
