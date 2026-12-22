package readline

import (
	"io"
	"os"
	"strings"
	"testing"

	"github.com/emirpasic/gods/v2/lists/arraylist"
)

func captureStdout(t *testing.T, f func()) string {
	t.Helper()

	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	stdout := os.Stdout
	os.Stdout = w
	func() {
		defer func() {
			os.Stdout = stdout
			w.Close()
		}()
		f()
	}()

	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}

// Deleting everything from the cursor to the end of the input leaves nothing to
// draw, so the cursor must stay on its line.
func TestDeleteToEndKeepsCursorLine(t *testing.T) {
	const lineWidth = 10

	tests := []struct {
		name   string
		input  string
		pos    int
		delete func(*Buffer)
		want   string
	}{
		{"kill at start", "hello", 0, (*Buffer).DeleteRemaining, ""},
		{"kill wrapped input at start", strings.Repeat("a", lineWidth+5), 0, (*Buffer).DeleteRemaining, ""},
		{"kill at start of wrapped line", strings.Repeat("a", lineWidth+5), lineWidth, (*Buffer).DeleteRemaining, strings.Repeat("a", lineWidth)},
		{"delete only character", "h", 0, (*Buffer).Delete, ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &Buffer{
				Buf:          arraylist.New[rune](),
				LineHasSpace: arraylist.New[bool](),
				Prompt:       &Prompt{Prompt: ">>> ", AltPrompt: "... "},
				LineWidth:    lineWidth,
				Width:        lineWidth + len(">>> "),
				Height:       24,
			}

			captureStdout(t, func() {
				for _, r := range tt.input {
					b.Add(r)
				}
				for b.Pos > tt.pos {
					b.MoveLeft()
				}
			})
			// Only the last deletion leaves the rest of the input empty.
			captureStdout(t, func() {
				for b.Buf.Size() > tt.pos+1 {
					b.Delete()
				}
			})
			out := captureStdout(t, func() { tt.delete(b) })

			if got := b.String(); got != tt.want {
				t.Errorf("buffer = %q, want %q", got, tt.want)
			}
			if strings.Contains(out, "\n") {
				t.Errorf("deleting moved to a new line: %q", out)
			}
		})
	}
}
