//go:build windows || darwin || linux

package ui

import (
	"context"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
)

// modelName is a model as the page names it, as modelName in ui.tsx does.
func modelName(name string) string { return catalog.Said(name) }

func capital(s string) string {
	if s == "" {
		return s
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

// A chat's first message names it at first, which often says little, as
// "hi" does. After its first reply, its model names it in a few words,
// unless the person has. While all they've done is say hello, it keeps their
// words, which tell it from the others better than "Casual greeting" would,
// and the model has another look after each of the next few.

const namePrompt = "You name conversations. Reply with only a title of 2 to 5 words for what the conversation is about, with a capital only on the first word and on names. No quotes, and no period. If the user has only said hello or made small talk, and there is no subject yet, reply with only the word none."

// nameChat names a chat when a turn in it ends, one chat at a time.
func (s *Server) nameChat(id string) {
	s.naming.Lock()
	defer s.naming.Unlock()
	defer s.chats.named(id)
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
	think, room := &api.ThinkValue{Value: false}, 48
	if levels := efforts(ctx, s.Client, model).Levels; !slices.Contains(levels, "off") {
		think, room = &api.ThinkValue{Value: levels[0]}, 400
	}
	stream := false
	var out strings.Builder
	var why string
	err := s.Client.Chat(ctx, &api.ChatRequest{
		Model: model,
		Messages: []api.Message{
			{Role: "system", Content: namePrompt},
			// On its own, some models would answer it.
			{Role: "user", Content: "<conversation>\n" + said + "\n</conversation>\n\nReply with only its title, or none."},
		},
		Stream:  &stream,
		Think:   think,
		Options: map[string]any{"num_predict": room, "temperature": 0.2},
	}, func(r api.ChatResponse) error {
		out.WriteString(r.Message.Content)
		why = r.DoneReason
		return nil
	})
	if err != nil || why == "length" {
		slog.Debug("couldn't name a chat", "error", err, "reason", why)
		return
	}
	if t := sentenceCase(cleanName(out.String()), said); t != "" && !strings.EqualFold(t, "none") {
		s.chats.rename(id, t, snap.Blocks[len(snap.Blocks)-1].ID)
	}
}

// recent is a chat's latest messages, n at most, as lines for naming it.
func recent(blocks []Block, n int) string {
	var lines []string
	for i := len(blocks) - 1; i >= 0 && len(lines) < n; i-- {
		b := blocks[i]
		who := map[string]string{"user": "User", "text": "Assistant"}[b.Kind]
		text := strings.Join(strings.Fields(b.Text), " ")
		if who == "" || text == "" || b.missed {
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

// inJSON is a title in the JSON some models write anyway.
var inJSON = regexp.MustCompile(`^[^{]{0,10}\{\s*"\w+"\s*:\s*"([^"\n]+)`)

// cleanName is a model's title as the list shows it: one line, without
// quotes, a label, or a period, or nothing if it has no words, or so many it's
// something else the model wrote.
func cleanName(s string) string {
	const quotes = "\"'“”‘’*`"
	// A # at the end can be a name's, as in C#, and so can a period at the
	// start, as in .NET.
	trim := func(s string) string {
		return strings.TrimRight(strings.TrimLeft(strings.TrimSpace(s), quotes+"#"), quotes+".")
	}
	s = strings.TrimSpace(s)
	if m := inJSON.FindStringSubmatch(s); m != nil {
		s = m[1]
	}
	s, _, _ = strings.Cut(strings.TrimSpace(trim(s)), "\n")
	s = trim(s)
	if !strings.ContainsFunc(s, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) {
		return ""
	}
	if label, rest, ok := strings.Cut(s, ":"); ok && strings.EqualFold(strings.TrimSpace(label), "title") {
		s = trim(rest)
	}
	s = strings.TrimSpace(strings.NewReplacer("**", "", "`", "").Replace(s))
	if len([]rune(s)) > 60 {
		return ""
	}
	return s
}

// pronoun is a word that's always a capital: I, or I'm.
var pronoun = regexp.MustCompile(`^I\b`)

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
		return unicode.IsUpper(r[0]) && strings.ToLower(string(r[1:])) == string(r[1:]) && !pronoun.MatchString(w)
	}
	if n := len(slices.DeleteFunc(slices.Clone(words[1:]), func(w string) bool { return !titled(w) })); n < 2 {
		return title
	}
	lower, upper := map[string]bool{}, map[string]bool{}
	split := func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }
	for _, w := range strings.FieldsFunc(said, split) {
		if strings.ToLower(w) == w {
			lower[w] = true
		} else if titled(w) {
			upper[strings.ToLower(w)] = true
		}
	}
	for i, w := range words[1:] {
		if !titled(w) {
			continue
		}
		// "Python," and "Alice's" are Python and Alice in the conversation.
		if k := strings.ToLower(strings.FieldsFunc(w, split)[0]); lower[k] || !upper[k] {
			words[i+1] = strings.ToLower(w)
		}
	}
	return strings.Join(words, " ")
}
