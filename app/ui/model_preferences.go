//go:build windows || darwin

package ui

import (
	"encoding/json"
	"net/http"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

// Keep tags and sources separate, while accepting both forms of cloud names
// and treating an omitted tag the same as :latest.
func preferenceKey(raw string) string {
	ref, err := modelref.ParseRef(raw)
	if err != nil || len(raw) > 1024 || strings.Contains(raw, "://") {
		return ""
	}
	name := model.ParseName(ref.Base)
	if !name.IsValid() {
		return ""
	}
	key := strings.ToLower(name.String())
	if ref.Source == modelref.ModelSourceCloud {
		key += ":cloud"
	}
	return key
}

func (s *Server) modelPreferences(w http.ResponseWriter, r *http.Request) error {
	raw := r.URL.Query().Get("model")
	key := preferenceKey(raw)
	if key == "" {
		return desktopError(w, 400, "Invalid model name.")
	}
	var prefs store.ModelPreferences
	if r.Method == http.MethodPut {
		if status := decodeDesktopJSON(w, r, &prefs, 2048); status != 0 {
			return invalidModelRequest(w, status)
		}
		if n := prefs.ContextLength; n != 0 && (n < 512 || n > 1<<20 || modelref.HasExplicitCloudSource(raw)) {
			return desktopError(w, 400, "Invalid local context length.")
		}
		if n := prefs.HistoryLimit; n != 0 && (n < 512 || n > 1<<20) {
			return desktopError(w, 400, "Invalid history limit.")
		}
		if prefs.Think != nil && prefs.Think.IsString() {
			level := prefs.Think.String()
			if len(level) > 128 || strings.TrimSpace(level) == "" {
				return desktopError(w, 400, "Invalid reasoning level.")
			}
		}
		if err := s.Store.SetModelPreferences(key, prefs); err != nil {
			return err
		}
	} else {
		var err error
		prefs, err = s.Store.ModelPreferences(key)
		if err != nil {
			return err
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	return json.NewEncoder(w).Encode(prefs)
}

// A tag can be replaced with a different model after its settings were saved.
// Always use the current manifest's limit. The serving length may only be the
// server default, so it must not cap a user-selected window.
func chatContextLength(n int, details *api.ShowResponse, local bool) int {
	if !local || n <= 0 {
		return 0
	}
	arch, _ := details.ModelInfo["general.architecture"].(string)
	if limit, ok := details.ModelInfo[arch+".context_length"].(float64); ok && limit > 0 && limit < float64(n) {
		return int(limit)
	}
	return n
}

// A cloud model owns its context allocation. An optional desktop budget only
// limits how many previous turns are shared. Keep the active turn intact,
// including every tool call and result, even if it alone exceeds the estimate.
func limitCloudHistory(req *api.ChatRequest, limit int) {
	if limit <= 0 {
		return
	}
	messages := req.Messages
	var turns []int
	for i, m := range messages {
		if m.Role == "user" {
			turns = append(turns, i)
		}
	}
	if len(turns) < 2 {
		return
	}
	// Count the system prefix and tool definitions once. Walk backwards so
	// long histories cost only one scan plus estimates of the recent turns.
	remaining := limit - agent.NewPromptBudget(limit, 1, "", req.Tools, "").Estimate(messages[:turns[0]])
	budget := agent.NewPromptBudget(limit, 1, "", nil, "")
	end := len(messages)
	for i := len(turns) - 1; i >= 0; i-- {
		turn := messages[turns[i]:end]
		remaining -= budget.Estimate(turn)
		for _, m := range turn {
			// PromptBudget excludes binary media. Match the chat fallback.
			remaining -= 768 * len(m.Images)
		}
		if remaining < 0 && end < len(messages) {
			// Filter only the outgoing request. The stored conversation and
			// instructions stay available when the user expands the window.
			kept := make([]api.Message, 0, turns[0]+len(messages)-end)
			for _, m := range messages[:end] {
				if m.Role == "system" {
					kept = append(kept, m)
				}
			}
			req.Messages = append(kept, messages[end:]...)
			return
		}
		end = turns[i]
	}
}
