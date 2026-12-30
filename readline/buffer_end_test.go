package readline

import "testing"

func TestMoveToEndAfterWideRuneWrap(t *testing.T) {
	for _, text := range []string{
		"abc界xy", // the gap before 界 pushes the cursor onto a third line
		"abc界x界", // two gaps
		"ab界xy",  // the wide rune fits exactly
	} {
		t.Run(text, func(t *testing.T) {
			b, err := NewBuffer(&Prompt{Prompt: ">>> ", AltPrompt: "... "})
			if err != nil {
				t.Fatal(err)
			}
			b.Width, b.LineWidth = 8, 4
			for _, r := range text {
				b.Add(r)
			}
			wantPos, wantDisplay := b.Pos, b.DisplayPos
			b.MoveToStart()
			b.MoveToEnd()
			if b.Pos != wantPos || b.DisplayPos != wantDisplay {
				t.Errorf("cursor after Home and End = (%d, %d), want (%d, %d)", b.Pos, b.DisplayPos, wantPos, wantDisplay)
			}
			b.MoveLeft()
			b.MoveToEnd()
			if b.DisplayPos != wantDisplay {
				t.Errorf("cursor after Left and End = %d, want %d", b.DisplayPos, wantDisplay)
			}
		})
	}
}
