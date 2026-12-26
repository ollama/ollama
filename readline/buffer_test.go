package readline

import "testing"

func TestDeleteRemaining(t *testing.T) {
	for _, tt := range []struct {
		name string
		text string
		left int
		want string
	}{
		{name: "ASCII", text: "abc", left: 1, want: "ab"},
		{name: "combining accent", text: "a\u0301bc", left: 1, want: "a\u0301b"},
		{name: "trailing combining accent", text: "ab\u0301", left: 1, want: "ab"},
		{name: "wide character", text: "界bc", left: 1, want: "界b"},
		{name: "at end", text: "a\u0301bc", want: "a\u0301bc"},
		{name: "empty"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			buf, err := NewBuffer(&Prompt{Prompt: ">>> ", AltPrompt: "... "})
			if err != nil {
				t.Fatal(err)
			}
			for _, r := range tt.text {
				buf.Add(r)
			}
			for range tt.left {
				buf.MoveLeft()
			}
			pos, displayPos := buf.Pos, buf.DisplayPos
			buf.DeleteRemaining()
			if got := buf.String(); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
			if buf.Pos != pos || buf.DisplayPos != displayPos {
				t.Errorf("cursor moved from (%d, %d) to (%d, %d)", pos, displayPos, buf.Pos, buf.DisplayPos)
			}
		})
	}
}
