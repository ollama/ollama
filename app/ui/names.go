//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
)

// special are words a model's name spells its own way.
var special = map[string]string{"gpt": "GPT", "oss": "OSS", "glm": "GLM", "deepseek": "DeepSeek", "minimax": "MiniMax", "pplx": "Perplexity", "mimo": "MiMo", "hy4": "HY4"}

var (
	wordNumber = regexp.MustCompile(`^([a-z]{3,})(\d[\d.]*)$`)
	sizeTag    = regexp.MustCompile(`^e?\d+(\.\d+)?[bm]$`)
	fromWhere  = regexp.MustCompile(`^.*/|(?i:-gguf)$`)
)

// modelName is a model as the page names it, as modelName in ui.tsx does:
// "gemma4:12b" is "Gemma 4 (12B)", "glm-5.4:cloud" is "GLM 5.4", and
// "hf.co/someone/Tuned-8B-GGUF:Q4_K_M" is "Tuned 8B".
func modelName(raw string) string {
	base, tag, _ := strings.Cut(strings.TrimSuffix(strings.TrimSuffix(raw, ":cloud"), "-cloud"), ":")
	base = fromWhere.ReplaceAllString(base, "")
	words := strings.Split(base, "-")
	for i, w := range words {
		if s, ok := special[w]; ok {
			words[i] = s
		} else if m := wordNumber.FindStringSubmatch(w); m != nil {
			words[i] = cmp.Or(special[m[1]], capital(m[1])) + " " + m[2]
		} else {
			words[i] = capital(w)
		}
	}
	family := strings.Join(words, " ")
	if base == "gpt-oss" {
		family = "GPT-OSS"
	}
	for _, t := range strings.Split(tag, "-") {
		if sizeTag.MatchString(t) {
			return family + " (" + strings.ToUpper(t) + ")"
		}
	}
	return family
}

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
	if t := sentenceCase(cleanName(out.String()), said); t != "" && !strings.EqualFold(t, "none") {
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

// inJSON is a title in the JSON some models write anyway.
var inJSON = regexp.MustCompile(`^[^{]{0,10}\{\s*"\w+"\s*:\s*"([^"\n]+)`)

// cleanName is a model's title as the list shows it: one line, without
// quotes, a label, or a period, or nothing if it has no words.
func cleanName(s string) string {
	const marks = "\"'“”‘’*#.`"
	s = strings.TrimSpace(s)
	if m := inJSON.FindStringSubmatch(s); m != nil {
		s = m[1]
	}
	s, _, _ = strings.Cut(strings.TrimSpace(strings.Trim(s, marks)), "\n")
	s = strings.Trim(strings.TrimSpace(s), marks)
	if !strings.ContainsFunc(s, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) {
		return ""
	}
	if label, rest, ok := strings.Cut(s, ":"); ok && strings.EqualFold(strings.TrimSpace(label), "title") {
		s = strings.Trim(strings.TrimSpace(rest), marks)
	}
	s = strings.TrimSpace(strings.NewReplacer("**", "", "`", "").Replace(s))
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
