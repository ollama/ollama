package hardware

import "testing"

func TestClean(t *testing.T) {
	cases := map[string]string{
		"Mac17,6":        "Mac17,6",
		"MacBookPro18,2": "MacBookPro18,2",
		" Mac17,6\n":     "Mac17,6",
		"":               "",
		"Mac17,\x006":    "",
		"Mac17,6é":       "",
	}
	for in, want := range cases {
		if got := clean(in); got != want {
			t.Errorf("clean(%q) = %q, want %q", in, got, want)
		}
	}
}
