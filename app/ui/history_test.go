//go:build windows || darwin

package ui

import (
	"bytes"
	"encoding/json"
	"image"
	"image/png"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/store"
)

// TestHistoryKeepsBlocks checks that every kind of block comes back from
// the database as it went in.
func TestHistoryKeepsBlocks(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	h := newHistory(st)

	at := time.Now().Truncate(time.Millisecond).UnixMilli()
	blocks := []Block{
		{Kind: "user", Text: "clean up the cart", Time: at},
		{Kind: "thinking", Text: "Look first.", Time: at},
		{Kind: "text", Text: "On it.", Time: at},
		{Kind: "tool", Name: "bash", Args: map[string]any{"command": "ls"}, State: "denied", Output: "declined", Time: at},
		{Kind: "tool", Name: "edit", Args: map[string]any{"path": "cart.js"}, State: "done", Output: "Updated cart.js (1 edit, 1 replacement).", Patch: "--- a/cart.js\n+++ b/cart.js\n", Time: at},
		{Kind: "text", Text: "Found **2** bugs.", Time: at},
		{Kind: "error", Text: "The model stopped.", Time: at},
		{Kind: "error", Text: "Sign in to use GLM 5.3.", Time: at, Problem: &Problem{Kind: "signin", Notice: catalog.Notice{Title: "Sign in to use GLM 5.3", Link: "Sign in"}}},
		{Kind: "end", Model: "glm-5.3:cloud", Time: at},
	}
	c := chat{ID: "c1", Title: "The cart", Created: time.UnixMilli(at)}
	if err := st.SetChat(toChat(c, blocks)); err != nil {
		t.Fatal(err)
	}
	got, back, said, err := h.read("c1")
	if err != nil {
		t.Fatal(err)
	}
	if got.Title != "The cart" || got.Model != "glm-5.3:cloud" {
		t.Errorf("chat = %+v", got)
	}
	if !reflect.DeepEqual(back, blocks) {
		a, _ := json.MarshalIndent(back, "", " ")
		b, _ := json.MarshalIndent(blocks, "", " ")
		t.Errorf("blocks came back as\n%s\nnot\n%s", a, b)
	}
	if list := h.list(); len(list) != 1 || list[0].Title != "The cart" {
		t.Errorf("list = %+v", list)
	}
	if len(said) != 2 || said[0].Content != "clean up the cart" || said[1].Content != "On it.\n\nFound **2** bugs." {
		t.Errorf("the model sees %+v", said)
	}
}

// TestHistoryReadsOldChats checks that a chat the Ollama app kept before
// opens with its messages, their files, and tool calls, each turn closed
// with the model that answered, and that the model carrying it on sees what
// the Ollama app sent: the files' text and the images.
func TestHistoryReadsOldChats(t *testing.T) {
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	var pic bytes.Buffer
	png.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	result := json.RawMessage(`{"results":["a"]}`)
	at := time.Now().Truncate(time.Millisecond)
	old := store.Chat{ID: "old", Title: "Search", CreatedAt: at, Messages: []store.Message{
		{Role: "user", Content: "search the web", Attachments: []store.File{{Filename: "notes.txt", Data: []byte("x")}}},
		{Role: "assistant", Thinking: "I should search.", Model: "gpt-oss:20b", ToolCalls: []store.ToolCall{{Type: "function", Function: store.ToolFunction{Name: "web_search", Arguments: `{"query":"ollama"}`}}}},
		{Role: "tool", ToolName: "web_search", ToolResult: &result},
		{Role: "assistant", Content: "Here's what I found.", Model: "gpt-oss:20b", UpdatedAt: at.Add(time.Minute)},
		{Role: "user", Content: "what's this?", Attachments: []store.File{{Filename: "photo.png", Data: pic.Bytes()}}},
		{Role: "assistant", Content: "A black square.", Model: "gemma4"},
	}}
	if err := st.SetChat(old); err != nil {
		t.Fatal(err)
	}
	_, blocks, said, err := newHistory(st).read("old")
	if err != nil {
		t.Fatal(err)
	}
	var kinds []string
	for _, b := range blocks {
		kinds = append(kinds, b.Kind)
	}
	if want := []string{"user", "thinking", "tool", "text", "end", "user", "text", "end"}; !reflect.DeepEqual(kinds, want) {
		t.Fatalf("kinds = %v, want %v", kinds, want)
	}
	if e := blocks[4]; e.Model != "gpt-oss:20b" || !e.Local || e.Time != at.Add(time.Minute).UnixMilli() {
		t.Errorf("first turn's end = %+v", e)
	}
	if e := blocks[7]; e.Model != "gemma4" {
		t.Errorf("second turn's end = %+v", e)
	}
	if len(said) != 4 || said[0].Content != "search the web\n--- File: notes.txt ---\nx\n--- End of notes.txt ---" ||
		said[1].Content != "Here's what I found." || said[2].Content != "what's this?" || len(said[2].Images) != 1 {
		t.Errorf("the model sees %+v", said)
	}
	if u := blocks[0]; u.Text != "search the web" || len(u.Files) != 1 || u.Files[0].Name != "notes.txt" || u.Files[0].Thumb != "" {
		t.Errorf("user = %q, files %+v", u.Text, u.Files)
	}
	if b := blocks[2]; b.Name != "web_search" || b.Args["query"] != "ollama" || b.Output != `{"results":["a"]}` || b.State != "done" {
		t.Errorf("tool = %+v", b)
	}
}
