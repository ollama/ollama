//go:build windows || darwin

package ui

import (
	"fmt"
	"strings"
	"testing"
)

// The list says what an agent is doing, or asks to do.
func TestNotes(t *testing.T) {
	for _, tt := range []struct {
		name          string
		args          map[string]any
		doing, asking string
	}{
		{"read", map[string]any{"path": "/shop/cart.js"}, "Reading cart.js", "Read cart.js"},
		{"edit", map[string]any{"path": "shop/cart.js"}, "Changing cart.js", "Change cart.js"},
		{"write", map[string]any{"path": "notes.md"}, "Changing notes.md", "Save notes.md"},
		{"bash", map[string]any{"command": "rm -rf build\necho done"}, "Running rm -rf build", "Run rm -rf build"},
		{"bash", map[string]any{}, "Running a command", "Run a command"},
		{"web_fetch", map[string]any{"url": "https://www.ollama.com/blog"}, "Reading ollama.com", "Read ollama.com"},
	} {
		if got := doing(tt.name, tt.args); got != tt.doing {
			t.Errorf("doing(%s) = %q, want %q", tt.name, got, tt.doing)
		}
		if got := asking(tt.name, tt.args); got != tt.asking {
			t.Errorf("asking(%s) = %q, want %q", tt.name, got, tt.asking)
		}
	}
}

func TestStreamedBlockSnapshots(t *testing.T) {
	cs := &chats{events: &Events{}}
	v := &view{}
	cs.write(v, "thinking", "one")
	first := v.pageBlocks()
	// Grow the transcript while a block is still being written.
	cs.add(v, Block{Kind: "notice", Text: "note"})
	cs.write(v, "thinking", " two")
	cs.write(v, "text", "three")
	cs.finish(v)
	cs.write(v, "text", "four")
	cs.write(v, "text", " five")

	if first[0].Text != "one" {
		t.Fatalf("earlier snapshot changed to %q", first[0].Text)
	}
	got := v.pageBlocks()
	if len(got) != 5 || got[0].Text != "one two" || got[1].Text != "note" ||
		got[2].Text != "three" || got[3].Kind != "end" || got[4].Text != "four five" {
		t.Fatalf("blocks = %+v", got)
	}
}

func BenchmarkStreamedReply(b *testing.B) {
	const delta = "word"
	const chunks = 16384
	want := strings.Repeat(delta, chunks)
	for _, n := range []int{0, 200} {
		b.Run(fmt.Sprintf("prior_blocks=%d", n), func(b *testing.B) {
			history := make([]Block, n, n+1)
			for i := range history {
				history[i] = Block{ID: fmt.Sprintf("b%d", i+1), Kind: "text"}
			}
			b.SetBytes(int64(len(want)))
			b.ReportAllocs()
			for b.Loop() {
				cs := &chats{events: &Events{}}
				v := &view{blocks: history, next: n}
				for range chunks {
					cs.write(v, "text", delta)
				}
				if len(v.blocks) != n+1 || v.blocks[n].Text != want || cs.events.Seq() != chunks+1 {
					b.Fatal("unexpected reply or number of events")
				}
			}
		})
	}
}
