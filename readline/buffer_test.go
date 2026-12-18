package readline

import "testing"

func TestBufferLineWidth(t *testing.T) {
	prompt := &Prompt{Prompt: ">>> "}
	for _, tt := range []struct {
		columns, wantWidth, wantLineWidth int
	}{
		{0, 80, 76},
		{3, 80, 76},
		{4, 80, 76},
		{12, 12, 8},
		{120, 120, 116},
	} {
		b := newBuffer(prompt, tt.columns, 24)
		if b.Width != tt.wantWidth || b.LineWidth != tt.wantLineWidth {
			t.Errorf("%d columns: got width %d and line width %d, want %d and %d", tt.columns, b.Width, b.LineWidth, tt.wantWidth, tt.wantLineWidth)
		}
	}
}
