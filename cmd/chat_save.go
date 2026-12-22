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

const saveChatHelp = "Save to chat.json or <name>.json"

var errChatFilename = errors.New("use a filename in the current folder, e.g. /save chat.json")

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
	if name == "." || !filepath.IsLocal(name) {
		return "", errChatFilename
	}
	return name + suffix, nil
}

func saveChatJSON(dir, name string, req api.ChatRequest, hideThinking bool) error {
	if len(name) <= len(".json") || !filepath.IsLocal(name) || strings.ContainsAny(name, `/\:`) ||
		strings.IndexFunc(name, unicode.IsSpace) >= 0 || strings.IndexFunc(name, unicode.IsControl) >= 0 {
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
