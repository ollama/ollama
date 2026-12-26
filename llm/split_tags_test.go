package llm

import (
	"strings"
	"testing"
)

func TestBreakSplitPreservedTags(t *testing.T) {
	var tail string
	a := breakSplitPreservedTags(&tail, "<tool", []string{"<tool_call>"})
	b := breakSplitPreservedTags(&tail, "_call>", []string{"<tool_call>"})
	got := a + b
	if got == "<tool_call>" {
		t.Fatal("split tag was not broken")
	}
	if strings.ReplaceAll(got, "\u200b", "") != "<tool_call>" {
		t.Fatalf("visible text changed: %q", got)
	}
}

func TestBreakSplitPreservedTagsKeepsWholeTag(t *testing.T) {
	var tail string
	if got := breakSplitPreservedTags(&tail, "<tool_call>", []string{"<tool_call>"}); got != "<tool_call>" {
		t.Fatalf("whole tag changed: %q", got)
	}
	if got := breakSplitPreservedTags(&tail, "x", nil); got != "x" {
		t.Fatalf("content changed without tags: %q", got)
	}
}
