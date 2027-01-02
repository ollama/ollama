//go:build windows || darwin || linux

package ui

import "testing"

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
