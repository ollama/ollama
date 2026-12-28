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
		{termenv.TrueColor, 80, 3},
		{termenv.ANSI256, 30, 3},
		{termenv.ANSI256, 28, 1},
		{termenv.ANSI, 80, 1},
		{termenv.Ascii, 80, 1},
	} {
		lipgloss.SetColorProfile(tc.profile)
		header := m.header()
		rows := rowTexts(header.render(tc.width, showing{}))
		if len(rows) != tc.rows || !strings.Contains(ansi.Strip(strings.Join(rows, "\n")), "/project") {
			t.Errorf("profile %v, width %d:\n%s", tc.profile, tc.width, strings.Join(rows, "\n"))
		}
		for _, row := range rows {
			if ansi.StringWidth(row) > tc.width {
				t.Errorf("wider than %d: %q", tc.width, row)
			}
		}
	}
	for _, row := range carrot {
		if ansi.StringWidth(row[0]) != carrotWidth || len(row[1]) != carrotWidth || len(row[2]) != carrotWidth {
			t.Errorf("uneven row %q", row)
		}
	}
}
