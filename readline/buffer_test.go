package readline

import (
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/mattn/go-runewidth"
)

// render returns the lines visible on a terminal of the given width after
// writing out, supporting only the control sequences used by Buffer.
func render(t *testing.T, out string, width int) []string {
	t.Helper()

	const height = 24
	screen := make([][]rune, height)
	for i := range screen {
		screen[i] = []rune(strings.Repeat(" ", width))
	}
	clearFrom := func(row, col int) {
		for ; col < width; col++ {
			screen[row][col] = ' '
		}
	}

	var row, col int
	rs := []rune(out)
	for i := 0; i < len(rs); i++ {
		switch {
		case rs[i] == '\n':
			row, col = row+1, 0
		case rs[i] == '\x1b':
			i += 2 // skip the escape and '['
			start := i
			for rs[i] == '?' || (rs[i] >= '0' && rs[i] <= '9') {
				i++
			}
			n, err := strconv.Atoi(string(rs[start:i]))
			if err != nil {
				n = 1
			}
			col = min(col, width-1)
			switch rs[i] {
			case 'A':
				row = max(row-n, 0)
			case 'B':
				row = min(row+n, height-1)
			case 'C':
				col = min(col+n, width-1)
			case 'D':
				col = max(col-n, 0)
			case 'G':
				col = n - 1
			case 'K':
				clearFrom(row, col)
			case 'J':
				clearFrom(row, col)
				for r := row + 1; r < height; r++ {
					clearFrom(r, 0)
				}
			case 'h', 'l':
			default:
				t.Fatalf("unsupported control sequence %q", string(rs[start-2:i+1]))
			}
		default:
			w := runewidth.RuneWidth(rs[i])
			if col+w > width {
				row, col = row+1, 0
			}
			screen[row][col] = rs[i]
			if w == 2 {
				screen[row][col+1] = ' '
			}
			col += w
		}
	}

	var lines []string
	for _, line := range screen {
		lines = append(lines, strings.TrimRight(string(line), " "))
	}
	for len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func captureStdout(t *testing.T, fn func()) string {
	t.Helper()

	f, err := os.CreateTemp(t.TempDir(), "stdout")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	stdout := os.Stdout
	os.Stdout = f
	defer func() { os.Stdout = stdout }()
	fn()

	if _, err := f.Seek(0, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	out, err := io.ReadAll(f)
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}

func TestBufferReplaceWrapped(t *testing.T) {
	const width = 12 // leaves 8 columns for input after the prompt

	cases := []struct {
		name  string
		input string
		left  int
	}{
		{name: "single line", input: "abc", left: 3},
		{name: "cursor at end", input: "abcdefghijklmnopqrst"},
		{name: "cursor on middle line", input: "abcdefghijklmnopqrst", left: 8},
		{name: "cursor at start", input: "abcdefghijklmnopqrst", left: 20},
		{name: "input fills line", input: "abcdefghijklmnop", left: 16},
		{name: "double-width at wrap", input: "abcdefg世hijklm"},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			out := captureStdout(t, func() {
				prompt := &Prompt{Prompt: ">>> ", AltPrompt: "... "}
				b, err := NewBuffer(prompt)
				if err != nil {
					t.Fatal(err)
				}
				b.Width = width
				b.LineWidth = width - len(prompt.Prompt)

				os.Stdout.WriteString("one\ntwo\nthree\n" + prompt.Prompt)
				for _, r := range tt.input {
					b.Add(r)
				}
				for range tt.left {
					b.MoveLeft()
				}
				b.Replace([]rune("new"))
			})

			want := []string{"one", "two", "three", ">>> new"}
			if got := render(t, out, width); !slices.Equal(got, want) {
				t.Errorf("screen = %q, want %q", got, want)
			}
		})
	}
}
