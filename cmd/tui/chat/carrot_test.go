package chat

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

func TestCarrotNeedsColorAndRoom(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	m := chatModel{state: State{SessionState: SessionState{Dir: "/a/long/way/down/to/the/project"}}}
	for _, tc := range []struct {
		profile termenv.Profile
		width   int
		rows    int
	}{
		{termenv.TrueColor, 80, 5},
		{termenv.ANSI256, 34, 5},
		{termenv.ANSI256, 28, 1},
		{termenv.ANSI, 80, 1},
		{termenv.Ascii, 80, 1},
	} {
		lipgloss.SetColorProfile(tc.profile)
		header := m.header()
		rows := header.render(tc.width, showing{})
		if len(rows) != tc.rows || !strings.Contains(ansi.Strip(strings.Join(rows, "\n")), "/project") {
			t.Errorf("profile %v, width %d:\n%s", tc.profile, tc.width, strings.Join(rows, "\n"))
		}
		for _, row := range rows {
			if ansi.StringWidth(row) > tc.width {
				t.Errorf("wider than %d: %q", tc.width, row)
			}
		}
	}
	for y := 0; y < len(carrot); y += 2 {
		for x := range carrot[y] {
			if len(carrot[y]) != len(carrot[y+1]) || carrot[y][x] != '.' && carrot[y+1][x] == '.' {
				t.Fatalf("color over nothing at row %d, column %d", y, x)
			}
		}
	}
}
