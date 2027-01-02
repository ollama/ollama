package nemochonk

import "testing"

func TestImageGrid(t *testing.T) {
	cfg := VisionConfig{Patch: 14, Merge: 2, MaxImageSize: 1540}
	for _, tc := range []struct {
		width, height int
		rows, cols    int
	}{
		{1, 1, 1, 1},
		{28, 29, 2, 1},
		{640, 427, 16, 23},
		{1540, 1540, 55, 55},
		{3000, 2000, 37, 55},
		{4000, 1, 1, 55},
		{3080, 57, 1, 55}, // 28.5 pixels rounds to even before aligning to patches.
		{58, 3080, 55, 2},
	} {
		rows, cols := cfg.ImageGrid(tc.width, tc.height)
		if rows != tc.rows || cols != tc.cols {
			t.Errorf("%dx%d: grid %dx%d, want %dx%d", tc.width, tc.height, rows, cols, tc.rows, tc.cols)
		}
	}
}
