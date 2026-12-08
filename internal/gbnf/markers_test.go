package gbnf

import "testing"

// TestMarkerScanNext checks that the state after a character is the
// longest suffix of the text so far that is a proper prefix of a closing, and
// that the automaton is done exactly when the text ends with a closing. The
// closings share a prefix and overlap, so a reset to the empty prefix on a
// mismatch would lose matches.
func TestMarkerScanNext(t *testing.T) {
	a := NewMarkerScan([]string{"<|x|>", "<|y|>", "y|>|"})
	state := 0
	for _, step := range []struct {
		r    rune
		want string
		done bool
	}{
		{r: '<', want: "<"},
		{r: '|', want: "<|"},
		{r: '<', want: "<"},
		{r: '|', want: "<|"},
		{r: 'y', want: "<|y"},
		{r: '|', want: "<|y|"},
		{r: '>', done: true},
		{r: '|', want: ""},
		{r: 'y', want: "y"},
		{r: '|', want: "y|"},
		{r: '>', want: "y|>"},
		{r: '<', want: "<"},
		{r: 'z', want: ""},
	} {
		to, marker := a.Next(state, step.r)
		done := marker >= 0
		if done != step.done || (!done && a.prefixes[to] != step.want) {
			t.Fatalf("after %q: state %q done %v, want state %q done %v", step.r, a.prefixes[to], done, step.want, step.done)
		}
		state = to
	}
}
