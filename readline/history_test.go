package readline

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadHistoryDoesNotRewriteFile(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	path := filepath.Join(home, ".ollama", "history")
	if err := os.Mkdir(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	var original strings.Builder
	for i := range 101 {
		fmt.Fprintf(&original, "prompt %d\n", i)
	}
	if err := os.WriteFile(path, []byte(original.String()), 0o600); err != nil {
		t.Fatal(err)
	}

	h, err := NewHistory()
	if err != nil {
		t.Fatal(err)
	}
	if h.Size() != h.Limit || h.Prev() != "prompt 100" {
		t.Fatal("expected the most recent prompts with the cursor at the end")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != original.String() {
		t.Fatal("loading history changed the file")
	}

	h.Add("new prompt")
	data, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(string(data), "prompt 100\nnew prompt\n") {
		t.Fatal("new prompt was not saved after loading history")
	}
}
