//go:build windows || darwin

package ui

import (
	"context"
	"log/slog"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
)

// The main chat carries on for as long as the app's used, so the title it
// began with soon says little. After each reply, its model names what it's
// about now, in a few words, and that's its title: the list shows it under
// Ollama's name.

const topicPrompt = "You name conversations. Reply with only a title of 2 to 5 words for what the conversation is about now, going by its latest messages. No quotes, and no period."

// retopic names what the main chat is about now, when a turn in it ends.
// It runs on its own, and a turn that ends while it does is named next
// time.
func (s *Server) retopic(id string) {
	if id != s.keptMain() || !s.naming.TryLock() {
		return
	}
	defer s.naming.Unlock()
	snap, ok := s.chats.snapshot(id)
	if !ok {
		return
	}
	said := recent(snap.Blocks, 6)
	if said == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	model := snap.Chat.Model
	if model == "" {
		model = s.prefs(ctx).Model
	}
	// A model that thinks thinks as little as it can, and has room to.
	think, room := &api.ThinkValue{Value: false}, 24
	if levels := efforts(ctx, s.Client, model).Levels; !slices.Contains(levels, "off") {
		think, room = &api.ThinkValue{Value: levels[0]}, 400
	}
	stream := false
	var out strings.Builder
	err := s.Client.Chat(ctx, &api.ChatRequest{
		Model: model,
		Messages: []api.Message{
			{Role: "system", Content: topicPrompt},
			{Role: "user", Content: said},
		},
		Stream:  &stream,
		Think:   think,
		Options: map[string]any{"num_predict": room, "temperature": 0.2},
	}, func(r api.ChatResponse) error {
		out.WriteString(r.Message.Content)
		return nil
	})
	if err != nil {
		slog.Debug("couldn't name the main chat's topic", "error", err)
		return
	}
	if t := cleanTopic(out.String()); t != "" {
		s.chats.rename(id, t)
	}
}

// recent is a chat's latest messages, n at most, as lines for naming it.
func recent(blocks []Block, n int) string {
	var lines []string
	for i := len(blocks) - 1; i >= 0 && len(lines) < n; i-- {
		b := blocks[i]
		who := map[string]string{"user": "User", "text": "Assistant", "answer": "Assistant"}[b.Kind]
		text := strings.Join(strings.Fields(b.Text), " ")
		if who == "" || text == "" {
			continue
		}
		if len(text) > 300 {
			text = text[:300] + "…"
		}
		lines = append(lines, who+": "+text)
	}
	slices.Reverse(lines)
	return strings.Join(lines, "\n")
}

// cleanTopic is a model's title as the list shows it: one line, without
// quotes, a label, or a period.
func cleanTopic(s string) string {
	const marks = `"'“”‘’*#.`
	s, _, _ = strings.Cut(strings.TrimSpace(s), "\n")
	s = strings.Trim(strings.TrimSpace(s), marks)
	if label, rest, ok := strings.Cut(s, ":"); ok && strings.EqualFold(strings.TrimSpace(label), "title") {
		s = strings.Trim(strings.TrimSpace(rest), marks)
	}
	s = strings.TrimSpace(s)
	if len([]rune(s)) > 48 {
		s = string([]rune(s)[:48])
	}
	return s
}
