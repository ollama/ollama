package readline

import (
	"testing"

	"github.com/emirpasic/gods/v2/lists/arraylist"
)

func TestHistoryRecallMovesCursorAcrossWrap(t *testing.T) {
	tests := []struct {
		name, draft, recalled string
		wantDisplayPos        int
	}{
		{"spaced draft to unspaced history", "abcde界", "ABCDEFG", 5},
		{"unspaced draft to spaced history", "abcdefg", "ABCDE界", 4},
		{"unspaced draft to unspaced history", "abcdefg", "ABCDEFG", 5},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prompt := &Prompt{Prompt: "> ", AltPrompt: "> "}
			buffer, err := NewBuffer(prompt)
			if err != nil {
				t.Fatal(err)
			}
			buffer.Width, buffer.LineWidth = 8, 6
			history := &History{Buf: arraylist.New[string](), Limit: 1}
			history.Add(tt.recalled)
			instance := &Instance{Prompt: prompt, History: history}
			for _, char := range tt.draft {
				buffer.Add(char)
			}
			var draft []rune
			instance.historyPrev(buffer, &draft)
			if got := buffer.String(); got != tt.recalled {
				t.Fatalf("recalled %q, want %q", got, tt.recalled)
			}

			buffer.MoveLeft()
			buffer.MoveLeft()
			if got := buffer.DisplayPos; got != tt.wantDisplayPos {
				t.Fatalf("display cursor after moving left twice = %d, want %d", got, tt.wantDisplayPos)
			}
			if got, want := buffer.Pos, len([]rune(tt.recalled))-2; got != want {
				t.Fatalf("text cursor after moving left twice = %d, want %d", got, want)
			}
			buffer.MoveRight()
			if got := buffer.DisplayPos; got != buffer.LineWidth {
				t.Fatalf("display cursor after moving right = %d, want %d", got, buffer.LineWidth)
			}

			instance.historyNext(buffer, &draft)
			if got := buffer.String(); got != tt.draft {
				t.Fatalf("restored draft %q, want %q", got, tt.draft)
			}
		})
	}
}
