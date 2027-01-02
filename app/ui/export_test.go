//go:build windows || darwin || linux

package ui

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestMarkdown(t *testing.T) {
	at := time.Date(2026, 12, 25, 12, 0, 0, 0, time.Local).UnixMilli()
	got := markdown(Transcript{Chat: Summary{Title: "A week in Lisbon", Model: "qwen4"}, Blocks: []Block{
		{Kind: "user", Text: "Plan it", Files: []Attached{{Name: "map.png"}}, Time: at},
		{Kind: "thinking", Text: "Hmm"},
		{Kind: "tool", Name: "read", Args: map[string]any{"path": "notes.md"}, State: "done"},
		{Kind: "tool", Name: "bash", Args: map[string]any{"command": "ls *.md\necho done"}, State: "done"},
		{Kind: "text", Text: "## Day one\n\nAlfama."},
		{Kind: "end", Model: "gemma4:12b"},
		{Kind: "user", Text: "Thanks"},
		{Kind: "text", Text: "Enjoy!"},
		{Kind: "end", Model: "glm-5.4:cloud"},
	}})
	want := `# A week in Lisbon

December 25, 2026

**You**

*map.png*

Plan it

**gemma4:12b**

*Read notes.md*

*Run* ` + "`ls *.md`" + `

## Day one

Alfama.

**You**

Thanks

**glm-5.4**

Enjoy!
`
	if got != want {
		t.Errorf("a chat is\n%s\nwant\n%s", got, want)
	}
}

// TestExport checks a chat's file is named for it, without what a file's name
// can't have.
func TestExport(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	id := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.rename", map[string]string{"id": id, "title": `Q3: up/down "report"?`})
	dir := t.TempDir()
	s.Host.SaveFile = func(name string) (string, error) { return filepath.Join(dir, name), nil }
	name := handle[string](t, s, "chat.export", map[string]string{"id": id})
	if want := "Q3- up-down -report.md"; name != want {
		t.Errorf("the file is %q, want %q", name, want)
	}
	if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
		t.Error(err)
	}
	s.Host.SaveFile = func(string) (string, error) { return "", nil }
	if name := handle[string](t, s, "chat.export", map[string]string{"id": id}); name != "" {
		t.Errorf("cancelled, it saved %q", name)
	}
}
