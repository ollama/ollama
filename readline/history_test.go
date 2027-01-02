package readline

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/emirpasic/gods/v2/lists/arraylist"
	"github.com/google/go-cmp/cmp"
)

func TestAddOmitsPromptWhileHistoryDisabled(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "history")
	h := &History{
		Buf:      arraylist.New[string](),
		Autosave: true,
		Limit:    100,
		Filename: path,
		Enabled:  true,
	}

	const (
		keptBefore = "prompt before history was disabled"
		hidden     = "prompt while history was disabled"
		keptAfter  = "prompt after history was enabled"
	)

	h.Add(keptBefore)
	h.Enabled = false
	h.Add(hidden)
	h.Enabled = true
	if err := h.Save(); err != nil {
		t.Fatalf("Save() error = %v", err)
	}
	h.Add(keptAfter)

	got := make([]string, h.Size())
	for i := range h.Size() {
		line, ok := h.Buf.Get(i)
		if !ok {
			t.Fatalf("history buffer missing line %d", i)
		}
		got[i] = line
	}
	want := []string{keptBefore, keptAfter}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("history buffer mismatch (-want +got):\n%s", diff)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile() error = %v", err)
	}
	if strings.Contains(string(data), hidden) {
		t.Errorf("history file contains prompt entered while history was disabled:\n%s", data)
	}
	wantFile := keptBefore + "\n" + keptAfter + "\n"
	if string(data) != wantFile {
		t.Errorf("history file = %q, want %q", data, wantFile)
	}
}

func TestAddResetsCursorWhileHistoryDisabled(t *testing.T) {
	h := &History{
		Buf:      arraylist.New[string](),
		Autosave: false,
		Limit:    100,
		Enabled:  true,
	}

	h.Add("A")
	h.Add("B")
	if h.Pos != 2 {
		t.Fatalf("Pos = %d, want 2 after loading history", h.Pos)
	}

	if got := h.Prev(); got != "B" {
		t.Fatalf("Prev() = %q, want %q", got, "B")
	}
	if h.Pos != 1 {
		t.Fatalf("Pos = %d, want 1 after Prev", h.Pos)
	}

	h.Enabled = false
	h.Add("prompt while history was disabled")

	if h.Size() != 2 {
		t.Fatalf("Size() = %d, want 2 (disabled add must not record)", h.Size())
	}
	if h.Pos != h.Size() {
		t.Fatalf("Pos = %d, want %d (cursor should reset to the end)", h.Pos, h.Size())
	}

	if got := h.Prev(); got != "B" {
		t.Fatalf("Prev() after disabled Add = %q, want %q", got, "B")
	}

	got := make([]string, h.Size())
	for i := range h.Size() {
		line, ok := h.Buf.Get(i)
		if !ok {
			t.Fatalf("history buffer missing line %d", i)
		}
		got[i] = line
	}
	if diff := cmp.Diff([]string{"A", "B"}, got); diff != "" {
		t.Errorf("history buffer mismatch (-want +got):\n%s", diff)
	}
}
