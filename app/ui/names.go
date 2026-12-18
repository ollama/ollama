//go:build windows || darwin

package ui

import (
	"context"
	"log/slog"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
)

// A chat's first message names it at first, which often says little, as
// "hi" does. After its first reply, its model names it in a few words,
// unless the person has.

const namePrompt = "You name conversations. Reply with only a title of 2 to 5 words for what the conversation is about, with a capital only on the first word and on names. No quotes, and no period."

// nameChat names a chat when a turn in it ends, one chat at a time.
func (s *Server) nameChat(id string) {
	s.naming.Lock()
	defer s.naming.Unlock()
	snap, ok := s.chats.nameless(id)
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
			{Role: "system", Content: namePrompt},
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
		slog.Debug("couldn't name a chat", "error", err)
		return
	}
	if t := sentenceCase(cleanName(out.String()), said); t != "" {
		s.chats.rename(id, t, false)
	}
}

// recent is a chat's latest messages, n at most, as lines for naming it.
func recent(blocks []Block, n int) string {
	var lines []string
	for i := len(blocks) - 1; i >= 0 && len(lines) < n; i-- {
		b := blocks[i]
		who := map[string]string{"user": "User", "text": "Assistant"}[b.Kind]
		text := strings.Join(strings.Fields(b.Text), " ")
		if who == "" || text == "" {
			continue
		}
		if len(text) > 300 {
			text = strings.ToValidUTF8(text[:300], "") + "…"
		}
		lines = append(lines, who+": "+text)
	}
	slices.Reverse(lines)
	return strings.Join(lines, "\n")
}

// cleanName is a model's title as the list shows it: one line, without
// quotes, a label, or a period.
func cleanName(s string) string {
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

// sentenceCase writes a title a model gave in Title Case as the app's titles
// are, with a capital only on the first word and on names: "Eggs Added To
// List" is "Eggs added to list". A name is a word the conversation writes
// with a capital, and never without, and one that's all capitals or has
// capitals inside, as HTML and iPhone do.
func sentenceCase(title, said string) string {
	words := strings.Fields(title)
	if len(words) < 3 {
		return title
	}
	titled := func(w string) bool {
		r := []rune(w)
		return unicode.IsUpper(r[0]) && strings.ToLower(string(r[1:])) == string(r[1:])
	}
	if n := len(slices.DeleteFunc(slices.Clone(words[1:]), func(w string) bool { return !titled(w) })); n < 2 {
		return title
	}
	lower, upper := map[string]bool{}, map[string]bool{}
	for _, w := range strings.FieldsFunc(said, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
		if strings.ToLower(w) == w {
			lower[w] = true
		} else if titled(w) {
			upper[strings.ToLower(w)] = true
		}
	}
	for i, w := range words[1:] {
		if k := strings.ToLower(w); titled(w) && (lower[k] || !upper[k]) {
			words[i+1] = k
		}
	}
	return strings.Join(words, " ")
}
