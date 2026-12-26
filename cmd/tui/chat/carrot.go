package chat

import (
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// carrot has an entry for each line of text: its characters, their colors and
// the colors behind them. "-" cuts the character out of the color behind it.
var carrot = [...][3]string{
	{"▗▙ ▟▖", "hg.gd", "..g.."},
	{"▖▄  ▗", "-d..-", "hoood"},
	{" ▖ ▗ ", ".-.-.", ".hod."},
}

const carrotWidth = 5

var carrotColors = map[byte]lipgloss.Color{'h': "215", 'o': "208", 'd': "166", 'g': "71"}

// besideCarrot draws the carrot with a line of text next to each of its lines.
func besideCarrot(text [len(carrot)]string) string {
	var lines []string
	for i, row := range carrot {
		var line strings.Builder
		for x, char := range []rune(row[0]) {
			front, behind := row[1][x], carrotColors[row[2][x]]
			style := lipgloss.NewStyle().Foreground(carrotColors[front]).Background(behind)
			if front == '-' {
				style = lipgloss.NewStyle().Foreground(behind).Reverse(true)
			}
			line.WriteString(style.Render(string(char)))
		}
		lines = append(lines, line.String()+"   "+text[i])
	}
	return strings.Join(lines, "\n")
}
