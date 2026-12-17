//go:build windows || darwin

package ui

import (
	"strings"
	"testing"
)

// Ollama's thinking values become efforts: off, on, or the model's levels.
func TestEffort(t *testing.T) {
	for _, tt := range []struct {
		value any
		want  string
	}{
		{true, "on"},
		{false, "off"},
		{"none", "off"},
		{"high", "high"},
		{"xhigh", "xhigh"},
		{"turbo", "turbo"},
		{nil, ""},
		{3, ""},
	} {
		if got := effort(tt.value); got != tt.want {
			t.Errorf("effort(%v) = %q, want %q", tt.value, got, tt.want)
		}
	}
}

// A picture ollama.com names by its path is on ollama.com.
func TestAvatar(t *testing.T) {
	for in, want := range map[string]string{
		"":                           "",
		"/avatars/jm.png":            OllamaDotCom + "/avatars/jm.png",
		"avatars/jm.png":             OllamaDotCom + "/avatars/jm.png",
		"https://cdn.example/jm.png": "https://cdn.example/jm.png",
	} {
		if got := avatar(in); got != want {
			t.Errorf("avatar(%q) = %q, want %q", in, got, want)
		}
	}
}

// Auto runs only with a cloud model: its reviewer is in the cloud.
func TestPolicy(t *testing.T) {
	for _, tt := range []struct{ model, mode, want string }{
		{"glm-5.4:cloud", "auto", "auto"},
		{"qwen4", "auto", "ask"},
		{"qwen4", "ask", "ask"},
		{"glm-5.4:cloud", "ask", "ask"},
	} {
		if got := (Prefs{Model: tt.model, Mode: tt.mode}).policy(); got != tt.want {
			t.Errorf("%s in %s: policy = %s, want %s", tt.model, tt.mode, got, tt.want)
		}
	}
}

// A model's title for the main chat loses its quotes, label and period.
func TestCleanTopic(t *testing.T) {
	for in, want := range map[string]string{
		"Planning a Lisbon trip":             "Planning a Lisbon trip",
		"\"Don Toliver's NITROUS.\"\nmore":   "Don Toliver's NITROUS",
		"Title: **Fixing the checkout bug**": "Fixing the checkout bug",
		"  ":                                 "",
		strings.Repeat("word ", 20):          strings.TrimSpace(strings.Repeat("word ", 20))[:48],
	} {
		if got := cleanTopic(in); got != want {
			t.Errorf("cleanTopic(%q) = %q, want %q", in, got, want)
		}
	}
}
