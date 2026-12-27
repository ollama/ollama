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
