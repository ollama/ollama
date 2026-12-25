package readline

import (
	"io"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/emirpasic/gods/v2/lists/arraylist"
	"github.com/mattn/go-runewidth"
)

// screen models the part of an xterm-compatible terminal that Buffer draws on.
// Writing to the last column leaves the cursor there until the next character
// wraps, so moving left from that state starts at the last column.
type screen struct {
	rows     [][]string
	row, col int
	wrapNext bool
}

func newScreen(width, height int) *screen {
	s := &screen{rows: make([][]string, height)}
	for i := range s.rows {
		s.rows[i] = strings.Split(strings.Repeat(" ", width), "")
	}
	return s
}

func (s *screen) write(t *testing.T, out string) {
	t.Helper()
	width := len(s.rows[0])
	for len(out) > 0 {
		if seq, ok := strings.CutPrefix(out, Esc+"["); ok {
			end := strings.IndexFunc(seq, func(r rune) bool { return r >= '@' && r <= '~' })
			n, err := strconv.Atoi(seq[:end])
			if err != nil {
				n = 1
			}
			switch seq[end] {
			case 'A':
				s.row = max(s.row-n, 0)
			case 'B':
				s.row = min(s.row+n, len(s.rows)-1)
			case 'C':
				s.col = min(s.col+n, width-1)
			case 'D':
				s.col = max(s.col-n, 0)
			case 'G':
				s.col = n - 1
			case 'K':
				for i := s.col; i < width; i++ {
					s.rows[s.row][i] = " "
				}
			case 'h', 'l':
			default:
				t.Fatalf("unhandled escape sequence %q", seq[:end+1])
			}
			s.wrapNext = false
			out = seq[end+1:]
			continue
		}

		r := []rune(out)[0]
		out = out[len(string(r)):]
		if r == '\n' {
			s.row, s.col, s.wrapNext = s.row+1, 0, false
			continue
		}

		w := runewidth.RuneWidth(r)
		if s.wrapNext || s.col+w > width {
			s.row, s.col, s.wrapNext = s.row+1, 0, false
		}
		s.rows[s.row][s.col] = string(r)
		if w == 2 {
			s.rows[s.row][s.col+1] = ""
		}
		s.col += w
		if s.col == width {
			s.col, s.wrapNext = width-1, true
		}
	}
}

func (s *screen) String() string {
	var lines []string
	for _, row := range s.rows {
		lines = append(lines, strings.TrimRight(strings.Join(row, ""), " "))
	}
	return strings.TrimRight(strings.Join(lines, "\n"), "\n")
}

func TestBackspaceOverLineWrap(t *testing.T) {
	const lineWidth = 6

	tests := []struct {
		name       string
		input      string
		left       int
		backspaces int
		typed      string
		want       string
		row, col   int
	}{
		{"back to the last column", "abcdefg", 0, 2, "", ">>> abcde", 0, 9},
		{"past the last column", "abcdefg", 0, 3, "", ">>> abcd", 0, 8},
		{"whole input", "abcdefg", 0, 7, "", ">>>", 0, 4},
		{"type again after the wrap", "abcdefg", 0, 2, "xy", ">>> abcdex\n... y", 1, 5},
		{"two wraps", "abcdefghijklm", 0, 9, "", ">>> abcd", 0, 8},
		{"wide characters", "日本語日", 0, 2, "", ">>> 日本", 0, 8},
		{"wide characters past the last column", "日本語日", 0, 3, "", ">>> 日", 0, 6},
		{"wide character that did not fit", "a日本語", 0, 2, "", ">>> a日", 0, 7},
		{"text after the cursor", "abcdefgh", 2, 1, "", ">>> abcdeg\n... h", 0, 9},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &Buffer{
				Buf:          arraylist.New[rune](),
				LineHasSpace: arraylist.New[bool](),
				Prompt:       &Prompt{Prompt: ">>> ", AltPrompt: "... "},
				LineWidth:    lineWidth,
				Width:        lineWidth + len(">>> "),
			}

			out := recordOutput(t, func() {
				os.Stdout.WriteString(b.Prompt.Prompt)
				for _, r := range tt.input {
					b.Add(r)
				}
				for range tt.left {
					b.MoveLeft()
				}
				for range tt.backspaces {
					b.Remove()
				}
				for _, r := range tt.typed {
					b.Add(r)
				}
			})

			s := newScreen(b.Width, 5)
			s.write(t, out)
			if got := s.String(); got != tt.want {
				t.Errorf("screen:\n%s\nwant:\n%s", got, tt.want)
			}
			if s.row != tt.row || s.col != tt.col {
				t.Errorf("cursor at row %d, column %d, want row %d, column %d", s.row, s.col, tt.row, tt.col)
			}
		})
	}
}

func recordOutput(t *testing.T, f func()) string {
	t.Helper()

	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	stdout := os.Stdout
	os.Stdout = w
	defer func() { os.Stdout = stdout }()
	f()
	w.Close()

	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}
