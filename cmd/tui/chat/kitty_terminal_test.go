package chat

import "testing"

func TestKittyTerminalWittyDetection(t *testing.T) {
	t.Setenv("TMUX", "")
	t.Setenv("STY", "")
	t.Setenv("KITTY_WINDOW_ID", "")
	t.Setenv("TERM_PROGRAM", "")

	tests := []struct {
		name string
		term string
		want bool
	}{
		{"kitty", "xterm-kitty", true},
		{"witty", "xterm-witty", true},
		{"other terminal", "xterm-256color", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("TERM", tt.term)
			if got := kittyTerminal(); got != tt.want {
				t.Errorf("kittyTerminal() = %v with TERM=%q, want %v", got, tt.term, tt.want)
			}
		})
	}
}

func TestKittyTerminalWittyEnvAndMultiplexer(t *testing.T) {
	t.Setenv("KITTY_WINDOW_ID", "")
	t.Setenv("TERM", "xterm-256color")
	t.Setenv("TERM_PROGRAM", "witty")
	t.Setenv("TMUX", "")
	t.Setenv("STY", "")

	if !kittyTerminal() {
		t.Error("TERM_PROGRAM=witty should enable Kitty graphics")
	}

	t.Setenv("TMUX", "/tmp/tmux-0")
	if kittyTerminal() {
		t.Error("kitty graphics must stay disabled inside a multiplexer")
	}
}
