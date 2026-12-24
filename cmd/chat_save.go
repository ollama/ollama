package cmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

const (
	saveChatHelp = "Save to chat.json or <name>.json"
	loadChatHelp = "Load from chat.json or <name>.json"
)

var errChatFilename = errors.New("use a filename in the current folder, e.g. chat.json")

func isChatJSON(name string) bool {
	return strings.EqualFold(filepath.Ext(name), ".json")
}

func taskChatFilename(name string) (string, error) {
	if name == "" {
		return "chat.json", nil
	}
	suffix := ".json"
	for isChatJSON(name) {
		suffix = filepath.Ext(name)
		name = strings.TrimSuffix(name, suffix)
	}
	if name == "." || !filepath.IsLocal(name) || !validChatFilename(name+suffix) {
		return "", errChatFilename
	}
	return name + suffix, nil
}

func validChatFilename(name string) bool {
	return len(name) > len(".json") && filepath.IsLocal(name) && !strings.ContainsAny(name, `/\:`) &&
		strings.IndexFunc(name, unicode.IsSpace) < 0 && strings.IndexFunc(name, unicode.IsControl) < 0
}

func loadChatJSON(dir, arg string) ([]api.Message, string, error) {
	name, err := taskChatFilename(arg)
	if err != nil {
		return nil, "", err
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, "", err
	}
	defer root.Close()
	info, err := root.Lstat(name)
	if err != nil {
		return nil, "", err
	}
	if !info.Mode().IsRegular() {
		return nil, "", fmt.Errorf("%s must be a regular file", name)
	}
	data, err := root.ReadFile(name)
	if err != nil {
		return nil, "", err
	}

	// A saved request may come from a different model, directory or tool policy.
	var chat struct {
		Messages []api.Message `json:"messages"`
	}
	if err := json.Unmarshal(data, &chat); err != nil {
		return nil, "", fmt.Errorf("load %s: %w", name, err)
	}
	messages := slices.DeleteFunc(chat.Messages, func(m api.Message) bool { return m.Role == "system" })
	if len(messages) == 0 {
		return nil, "", fmt.Errorf("no conversation in %s", name)
	}
	for _, msg := range messages {
		switch msg.Role {
		case "user", "assistant", "tool":
		default:
			return nil, "", fmt.Errorf("invalid message role %q in %s", msg.Role, name)
		}
	}
	return messages, fmt.Sprintf("Loaded %s · %d messages", name, len(messages)), nil
}

func saveChatJSON(dir, name string, req api.ChatRequest, hideThinking bool) error {
	if !validChatFilename(name) {
		return errChatFilename
	}
	if !slices.ContainsFunc(req.Messages, func(m api.Message) bool { return m.Role != "system" }) {
		return errors.New("no conversation to save")
	}
	if hideThinking {
		req.Messages = slices.Clone(req.Messages)
		for i := range req.Messages {
			req.Messages[i].Thinking = ""
		}
	}

	path := filepath.Join(dir, name)
	file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if errors.Is(err, os.ErrExist) {
		return fmt.Errorf("%s already exists, choose another filename", name)
	}
	if err != nil {
		return err
	}
	enc := json.NewEncoder(file)
	enc.SetIndent("", "  ")
	if err := errors.Join(enc.Encode(req), file.Close()); err != nil {
		os.Remove(path)
		return fmt.Errorf("save %s: %w", name, err)
	}
	return nil
}
