package fileedit

import (
	"strings"
	"testing"
)

func TestPlanAppliesTheSameEditsWithinLimit(t *testing.T) {
	for _, tt := range []struct {
		args map[string]any
		want string
	}{
		{map[string]any{"old_text": "a", "new_text": "long", "replace_all": true}, "longbbclong"},
		{map[string]any{"edits": `[{"oldText":"ca","newText":"abc"}]`, "old_text": "abb", "new_text": "new"}, "newabc"},
	} {
		plan, err := Parse(tt.args)
		if err != nil {
			t.Fatal(err)
		}
		if got, n, err := plan.Apply("notes", "abbca", len(tt.want)); err != nil || n != 2 || got != tt.want {
			t.Fatalf("got %q, %d, %v, want %q", got, n, err, tt.want)
		}
		if _, _, err := plan.Apply("notes", "abbca", len(tt.want)-1); err == nil || !strings.Contains(err.Error(), "too large") {
			t.Fatalf("size limit error: %v", err)
		}
	}
}

func TestPlanKeepsLineEndings(t *testing.T) {
	for _, tt := range []struct{ name, content, oldText, newText, want string }{
		{"windows", "one\r\ntwo\r\nthree\r\n", "one\ntwo", "1\n2\n2b", "1\r\n2\r\n2b\r\nthree\r\n"},
		{"windows, as the file has them", "one\r\ntwo\r\n", "one\r\ntwo", "1\r\n2", "1\r\n2\r\n"},
		{"unix", "one\ntwo\n", "one\ntwo", "1\n2", "1\n2\n"},
		{"both", "one\r\ntwo\nthree\r\n", "two\n", "2\n", "one\r\n2\nthree\r\n"},
	} {
		plan, err := Parse(map[string]any{"old_text": tt.oldText, "new_text": tt.newText})
		if err != nil {
			t.Fatal(err)
		}
		if got, _, err := plan.Apply("notes", tt.content, 1000); err != nil || got != tt.want {
			t.Errorf("%s: got %q, %v, want %q", tt.name, got, err, tt.want)
		}
	}
}
