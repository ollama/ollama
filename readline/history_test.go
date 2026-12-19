package readline

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func newHistoryInTempHome(t *testing.T) (*History, string) {
	t.Helper()

	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	h, err := NewHistory()
	if err != nil {
		t.Fatalf("NewHistory() error = %v", err)
	}

	return h, filepath.Join(home, ".ollama", "history")
}

func readHistoryFile(t *testing.T, path string) string {
	t.Helper()

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%q) error = %v", path, err)
	}
	return string(data)
}

func historyEntries(t *testing.T, h *History) []string {
	t.Helper()

	entries := make([]string, 0, h.Size())
	for i := range h.Size() {
		entry, ok := h.Buf.Get(i)
		if !ok {
			t.Fatalf("history buffer is missing entry %d", i)
		}
		entries = append(entries, entry)
	}
	return entries
}

func TestDisabledHistoryDoesNotRecordOrPersist(t *testing.T) {
	h, path := newHistoryInTempHome(t)

	h.Add("before")
	h.Enabled = false
	h.Add("during")

	if diff := cmp.Diff([]string{"before"}, historyEntries(t, h)); diff != "" {
		t.Fatalf("buffer after disabled Add (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff("before\n", readHistoryFile(t, path)); diff != "" {
		t.Fatalf("file after disabled Add (-want +got):\n%s", diff)
	}

	h.Enabled = true
	h.Add("after")

	if diff := cmp.Diff([]string{"before", "after"}, historyEntries(t, h)); diff != "" {
		t.Fatalf("buffer after re-enabling (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff("before\nafter\n", readHistoryFile(t, path)); diff != "" {
		t.Fatalf("file after re-enabling (-want +got):\n%s", diff)
	}
}

func TestReadlineHistoryToggleDoesNotRecordDisabledPrompts(t *testing.T) {
	h, path := newHistoryInTempHome(t)
	r := &Instance{History: h}

	r.HistoryDisable()
	h.Add("during")
	r.HistoryEnable()
	h.Add("after")

	if diff := cmp.Diff([]string{"after"}, historyEntries(t, h)); diff != "" {
		t.Fatalf("buffer after toggle (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff("after\n", readHistoryFile(t, path)); diff != "" {
		t.Fatalf("file after toggle (-want +got):\n%s", diff)
	}
}

func TestDisabledHistoryKeepsCursorAtTip(t *testing.T) {
	h, _ := newHistoryInTempHome(t)
	h.Autosave = false

	h.Add("one")
	h.Add("two")
	if got := h.Prev(); got != "two" {
		t.Fatalf("Prev() = %q, want %q", got, "two")
	}

	h.Enabled = false
	h.Add("during")

	if h.Pos != h.Size() {
		t.Fatalf("Pos = %d, want %d after disabled Add", h.Pos, h.Size())
	}
	if got := h.Prev(); got != "two" {
		t.Fatalf("Prev() after disabled Add = %q, want %q", got, "two")
	}
	if diff := cmp.Diff([]string{"one", "two"}, historyEntries(t, h)); diff != "" {
		t.Fatalf("buffer after disabled Add (-want +got):\n%s", diff)
	}
}
