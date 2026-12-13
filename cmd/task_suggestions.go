package cmd

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/types/model"
)

const (
	maxSuggestionRunes    = 80
	suggestionCloudModel  = "deepseek-v4.1-flash:cloud"
	suggestionInstruction = "Write one short, specific request the user could type next in Ollama. Use the folder clues or continue the latest exchange. Return just that request, one plain-text line under 80 characters. No commands, quotes, labels, or explanation."
)

func (t *taskSession) suggestion(user, answer string) chatui.Suggest {
	if t.sessionCtx == nil || t.cloud && (!t.cloudEnabled || envconfig.NoCloud()) {
		return nil
	}
	client := t.client
	id := agent.InteractiveModelID(t.opts.Model, t.cloud)
	think, budget := suggestionThinking(t.info)
	if t.cloud {
		id, think, budget = suggestionCloudModel, &api.ThinkValue{Value: false}, 64
	}
	dir := ""
	if user == "" && t.enabled() && !t.homePending {
		dir = t.dir
	}
	// Retain only the excerpts when the event loop receives a completed turn.
	user, answer = suggestionExcerpt(user, 240), suggestionExcerpt(answer, 320)
	return func(ctx context.Context) string {
		ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		prompt := "Suggest a useful first request for this folder."
		if user != "" {
			prompt = "User request: " + user + "\nFinal answer: " + answer
		} else if clues := directoryClues(ctx, dir); clues != "" {
			prompt += " Folder clues: " + clues + "."
		}
		if ctx.Err() != nil {
			return ""
		}
		req := api.ChatRequest{
			Model: id, Think: think, IgnoreModelMessages: true,
			Messages: []api.Message{{Role: "system", Content: suggestionInstruction}, {Role: "user", Content: prompt}},
			Options:  map[string]any{"num_predict": budget},
		}
		var content strings.Builder
		var text string
		complete := errors.New("suggestion complete")
		err := client.Chat(ctx, &req, func(response api.ChatResponse) error {
			chunk := response.Message.Content
			if response.Message.Role != "" && response.Message.Role != "assistant" || len(response.Message.ToolCalls) != 0 || response.DoneReason == "length" || content.Len()+len(chunk) > maxSuggestionRunes*utf8.UTFMax+2 {
				return complete
			}
			content.WriteString(chunk)
			if response.Done || strings.HasSuffix(chunk, "\n") && strings.TrimSpace(content.String()) != "" {
				text = validSuggestion(content.String())
				return complete
			}
			return nil
		})
		if !errors.Is(err, complete) || ctx.Err() != nil {
			return ""
		}
		return text
	}
}

func suggestionThinking(info *api.ShowResponse) (*api.ThinkValue, int) {
	controls := info.Thinking
	if !controls.Valid() || !slices.Contains(info.Capabilities, model.CapabilityThinking) {
		return nil, 64
	}
	for _, off := range []any{false, "off", "none"} {
		if controls.Supports(off) {
			return &api.ThinkValue{Value: off}, 64
		}
	}
	for _, level := range []string{"minimal", "low", "medium", "high", "xhigh", "max"} {
		if controls.Supports(level) {
			return &api.ThinkValue{Value: level}, 512
		}
	}
	return &api.ThinkValue{Value: controls.Values[0]}, 512
}

func directoryClues(ctx context.Context, dir string) string {
	if ctx.Err() != nil || dir == "" || filepath.Dir(dir) == dir {
		return ""
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return ""
	}
	defer root.Close()
	cwd, err := root.Stat(".")
	if err != nil {
		return ""
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	homeInfo, err := os.Stat(home)
	if err != nil || os.SameFile(cwd, homeInfo) {
		return ""
	}
	var clues []string
	for _, marker := range []struct {
		name, clue string
		directory  bool
	}{
		{"go.mod", "Go module", false},
		{"Cargo.toml", "Rust package", false},
		{"package.json", "JavaScript package", false},
		{"pyproject.toml", "Python project", false},
		{"tests", "tests", true},
		{"docs", "documentation", true},
	} {
		if ctx.Err() != nil {
			break
		}
		info, err := root.Lstat(marker.name)
		if err == nil && (marker.directory && info.IsDir() || !marker.directory && info.Mode().IsRegular()) {
			clues = append(clues, marker.clue)
		}
	}
	return strings.Join(clues, ", ")
}

func suggestionExcerpt(text string, limit int) string {
	text = strings.TrimSpace(text)
	for i := range text {
		if limit == 0 {
			text = text[:i]
			break
		}
		limit--
	}
	return strings.Clone(strings.TrimSpace(text))
}

func validSuggestion(text string) string {
	text = strings.Trim(text, " \n")
	first, _ := utf8.DecodeRuneInString(text)
	if !utf8.ValidString(text) || !unicode.IsLetter(first) || utf8.RuneCountInString(text) > maxSuggestionRunes {
		return ""
	}
	for _, r := range text {
		if !unicode.IsPrint(r) || r == utf8.RuneError {
			return ""
		}
	}
	return text
}

func (t *taskSession) followupSuggestion(result *agent.RunResult, user api.Message, skill string) chatui.Suggest {
	if !t.cloud || result == nil || result.Status != agent.RunStatusDone || result.Latest.DoneReason == "length" || len(result.Messages) == 0 ||
		skill != "" || len(user.Images) != 0 || strings.TrimSpace(user.Content) == "" || strings.HasPrefix(strings.TrimSpace(user.Content), "/") {
		return nil
	}
	last := result.Messages[len(result.Messages)-1]
	if last.Role != "assistant" || len(last.ToolCalls) != 0 || strings.TrimSpace(last.Content) == "" {
		return nil
	}
	return t.suggestion(user.Content, last.Content)
}
