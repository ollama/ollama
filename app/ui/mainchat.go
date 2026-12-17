//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"errors"
)

// The app has one main chat, which carries on for as long as the app is
// used, as Muse's does; every other chat is a side chat beside it. The main
// chat's ID is kept with the chat settings, and it can't be deleted.

var errMainChat = errors.New("the main chat can't be deleted")

// mainChat returns the main chat's ID, starting one if there isn't one:
// none was kept, or the one kept was never said anything in, so it wasn't
// kept itself.
func (s *Server) mainChat(ctx context.Context) (string, error) {
	s.mainMu.Lock()
	defer s.mainMu.Unlock()
	if id := s.keptMain(); id != "" && s.exists(id) {
		return id, nil
	}
	c, err := s.chats.create(s.prefs(ctx), false)
	if err != nil {
		return "", err
	}
	return c.ID, s.keepMain(c.ID)
}

// exists says whether a chat is open here or kept.
func (s *Server) exists(id string) bool {
	if _, ok := s.chats.summary(id); ok {
		return true
	}
	_, _, _, err := s.history.read(id)
	return err == nil
}

// keptMain returns the main chat's ID as kept, or "".
func (s *Server) keptMain() string {
	var saved struct {
		Main string `json:"main"`
	}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		json.Unmarshal(data, &saved)
	}
	return saved.Main
}

// keepMain keeps the main chat's ID. The chat settings may hold other
// apps' settings too, so only it changes.
func (s *Server) keepMain(id string) error {
	saved := map[string]any{}
	if data, err := s.Store.ChatSettings(); err == nil && len(data) > 0 {
		json.Unmarshal(data, &saved)
	}
	saved["main"] = id
	data, err := json.Marshal(saved)
	if err != nil {
		return err
	}
	return s.Store.SetChatSettings(data)
}
