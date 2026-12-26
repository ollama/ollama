package chat

import (
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// carrot has two rows of pixels for each line of text. A pixel in the upper row
// needs one under it, or Terminal shows a stray line there.
var carrot = []string{
	"..g.k.g..",
	"..gkkgg..",
	".hhooood.",
	"hhooooodd",
	"hdddooood",
	"hoooooddd",
	".hoooodd.",
	".ooddddd.",
	"...odd...",
	"...ddd...",
}

var carrotColors = map[byte]lipgloss.Color{'h': "215", 'o': "208", 'd': "166", 'g': "71", 'k': "65"}

// besideCarrot draws the carrot with the text next to its body.
func besideCarrot(text ...string) string {
	var lines []string
	for y := 0; y < len(carrot); y += 2 {
		var line strings.Builder
		for x := range len(carrot[y]) {
			top, bottom := carrotColors[carrot[y][x]], carrotColors[carrot[y+1][x]]
			style, half := lipgloss.NewStyle(), "▄"
			if top != "" {
				style = style.Background(top)
			}
			if top == bottom {
				half = " "
			} else {
				style = style.Foreground(bottom)
			}
			line.WriteString(style.Render(half))
		}
		if at := y/2 - 1; at >= 0 && at < len(text) {
			line.WriteString("   " + text[at])
		}
		lines = append(lines, line.String())
	}
	return strings.Join(lines, "\n")
}
