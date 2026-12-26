//go:build windows || darwin

package ui

import (
	"strings"
	"testing"
)

// TestInstructions checks a model is told its name and where it runs.
func TestInstructions(t *testing.T) {
	cs := &chats{}
	for _, tt := range []struct {
		name                string
		cloud, persona, off bool
		want                string
	}{
		{"gemma4:12b", false, false, false, "You are Gemma 4 (12B), running on the user's computer, in the Ollama app."},
		{"glm-5.3:cloud", true, false, true, "You are GLM 5.3, running in Ollama's cloud."},
		{"mario", false, true, true, "You run on the user's computer"},
		{"someone/tuned:latest", false, false, false, "You run on the user's computer"},
	} {
		got := cs.instructions(tt.name, tt.cloud, tt.persona, tt.off)
		if !strings.HasPrefix(got, tt.want) {
			t.Errorf("instructions(%q) = %q, want it to start %q", tt.name, got, tt.want)
		}
		if says := strings.Contains(got, "You can't work with files"); says != tt.off {
			t.Errorf("instructions(%q) says it can't work with files: %v, want %v", tt.name, says, tt.off)
		}
	}
}

func TestModelName(t *testing.T) {
	for raw, want := range map[string]string{
		"gemma4:12b":           "Gemma 4 (12B)",
		"glm-5.4:cloud":        "GLM 5.4",
		"gemma4:31b-cloud":     "Gemma 4 (31B)",
		"someone/tuned:latest": "Tuned",
		"hf.co/someone/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M": "Meta Llama 3.1 8B Instruct",
	} {
		if got := modelName(raw); got != want {
			t.Errorf("modelName(%q) = %q, want %q", raw, got, want)
		}
	}
}

// TestSentenceCase checks a model's Title Case title is written as the
// app's titles are, keeping names.
func TestSentenceCase(t *testing.T) {
	for _, c := range []struct{ title, said, want string }{
		{"Eggs Added To List Md", "User: echo eggs >> list.md\nAssistant: Done.", "Eggs added to list md"},
		{"Plan A Trip To Lisbon", "User: plan a trip to Lisbon for me", "Plan a trip to Lisbon"},
		{"Llamas HTML Page Created", "User: make an html page about llamas", "Llamas HTML page created"},
		{"Hello Sam", "User: hi", "Hello Sam"},
		{"Fix the cart total", "User: Fix The Cart", "Fix the cart total"},
		{"Set Up iPhone Backup", "User: set up my iPhone backup", "Set up iPhone backup"},
		{"Plan a Trip to Lisbon", "User: plan a trip to Lisbon", "Plan a trip to Lisbon"},
	} {
		if got := sentenceCase(c.title, c.said); got != c.want {
			t.Errorf("sentenceCase(%q) = %q, want %q", c.title, got, c.want)
		}
	}
}
