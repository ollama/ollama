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
