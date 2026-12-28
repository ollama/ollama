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
	for _, tt := range []struct {
		name    string
		content string
		args    map[string]any
		want    string
	}{
		{
			name:    "several lines",
			content: "a\r\nb\r\nc\r\n",
			args:    map[string]any{"old_text": "a\nb\n", "new_text": "a\nx\ny\n"},
			want:    "a\r\nx\r\ny\r\nc\r\n",
		},
		{
			name:    "added lines",
			content: "a\r\nb\r\n",
			args:    map[string]any{"old_text": "b", "new_text": "x\ny"},
			want:    "a\r\nx\r\ny\r\n",
		},
		{
			name:    "every match",
			content: "a\r\nb\r\na\r\nb\r\n",
			args:    map[string]any{"old_text": "a\nb", "new_text": "c\nd", "replace_all": true},
			want:    "c\r\nd\r\nc\r\nd\r\n",
		},
		{
			name:    "chosen by the edit",
			content: "a\r\nb\r\n",
			args:    map[string]any{"old_text": "a\r\nb\r\n", "new_text": "a\nb\n"},
			want:    "a\nb\n",
		},
		{
			name:    "mixed file",
			content: "a\r\nb\nc\n",
			args:    map[string]any{"old_text": "b\nc", "new_text": "x\ny"},
			want:    "a\r\nx\ny\n",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			plan, err := Parse(tt.args)
			if err != nil {
				t.Fatal(err)
			}
			if got, _, err := plan.Apply("notes", tt.content, len(tt.want)); err != nil || got != tt.want {
				t.Fatalf("got %q, %v, want %q", got, err, tt.want)
			}
		})
	}
}
