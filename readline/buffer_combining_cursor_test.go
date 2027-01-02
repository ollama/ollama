package readline

import (
	"os"
	"testing"

	"github.com/emirpasic/gods/v2/lists/arraylist"
)

func TestMoveAcrossCombiningMark(t *testing.T) {
	tests := []struct {
		name                    string
		move                    func(*Buffer)
		pos, wantPos, lineWidth int
	}{
		{"left", (*Buffer).MoveLeft, 2, 1, 10},
		{"right", (*Buffer).MoveRight, 1, 2, 10},
		{"left at wrap", (*Buffer).MoveLeft, 2, 1, 1},
		{"right at wrap", (*Buffer).MoveRight, 1, 2, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			output, err := os.CreateTemp(t.TempDir(), "terminal-")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = output.Close() })
			originalStdout := os.Stdout
			os.Stdout = output
			t.Cleanup(func() { os.Stdout = originalStdout })

			buf := &Buffer{
				DisplayPos:   1,
				Pos:          tt.pos,
				Buf:          arraylist.New('e', '\u0301', 'x'),
				LineHasSpace: arraylist.New[bool](),
				Prompt:       &Prompt{Prompt: ">>> ", AltPrompt: "... "},
				LineWidth:    tt.lineWidth,
				Width:        tt.lineWidth + 4,
			}
			tt.move(buf)

			if buf.Pos != tt.wantPos || buf.DisplayPos != 1 {
				t.Errorf("positions = (%d, %d), want (%d, 1)", buf.Pos, buf.DisplayPos, tt.wantPos)
			}
			data, err := os.ReadFile(output.Name())
			if err != nil {
				t.Fatal(err)
			}
			if len(data) != 0 {
				t.Errorf("moving over a combining mark wrote %q to the terminal", data)
			}
		})
	}
}
