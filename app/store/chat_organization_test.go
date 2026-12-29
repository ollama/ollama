//go:build windows || darwin

package store

import (
	"database/sql"
	"errors"
	"strings"
	"testing"
)

func TestHistoryOrganization(t *testing.T) {
	s, cleanup := setupTestStore(t)
	defer cleanup()
	history := func() ChatHistory {
		t.Helper()
		h, err := s.ChatHistory()
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	if h := history(); h.GroupBy != "recent" || h.Width != 264 || h.Categories == nil || h.Assignments == nil {
		t.Fatalf("unexpected defaults: %+v", h)
	}
	for _, view := range []HistoryView{{Width: 387}, {GroupBy: "category"}} {
		if err := s.UpdateHistoryView(view); err != nil {
			t.Fatal(err)
		}
	}
	chat := NewChat("build")
	chat.Messages = []Message{NewMessage("user", "first", &MessageOptions{Attachments: []File{{Filename: "sample.txt", Data: []byte("sample")}}})}
	if err := s.SetChat(*chat); err != nil {
		t.Fatal(err)
	}
	if err := s.SetChatFavorite(chat.ID, true); err != nil {
		t.Fatal(err)
	}
	name, title := "  Études ", "Project"
	edit := ChatEdit{Title: &title, NewCategory: &name, ChatAssignment: ChatAssignment{Status: "active"}}
	if err := s.OrganizeChat(chat.ID, edit); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendMessage(chat.ID, NewMessage("assistant", "second", nil)); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	s = &Store{DBPath: s.DBPath}
	defer s.Close()
	h := history()
	if len(h.Categories) != 1 || h.Categories[0].Name != "Études" || h.GroupBy != "category" || h.Width != 387 {
		t.Fatalf("persistence: %+v", h)
	}
	id := h.Categories[0].ID
	if a := h.Assignments[chat.ID]; a.Status != "active" || a.CategoryID != id {
		t.Fatalf("assignment: %+v", a)
	}
	if err := s.SaveChatCategory(0, "e\u0301TUDES"); !errors.Is(err, ErrCategoryExists) {
		t.Fatalf("duplicate: %v", err)
	}
	title = "must not be applied"
	for _, bad := range []ChatEdit{
		edit,
		{Title: &title, ChatAssignment: ChatAssignment{CategoryID: id + 100}},
		{Title: &title, ChatAssignment: ChatAssignment{Status: "unknown"}},
	} {
		if err := s.OrganizeChat(chat.ID, bad); err == nil {
			t.Fatalf("accepted invalid request: %+v", bad)
		}
	}
	if err := s.SaveChatCategory(id, "New name"); err != nil {
		t.Fatal(err)
	}
	if h := history(); h.Categories[0].Name != "New name" || h.Assignments[chat.ID].CategoryID != id {
		t.Fatal(h)
	}
	if err := s.DeleteChatCategory(id); err != nil {
		t.Fatal(err)
	}
	if h := history(); len(h.Categories) != 0 || h.Assignments[chat.ID] != (ChatAssignment{Status: "active"}) {
		t.Fatal(h)
	}
	got, err := s.Chat(chat.ID)
	if err != nil || got.Title != "Project" || !got.Favorite || len(got.Messages) != 2 || string(got.Messages[0].Attachments[0].Data) != "sample" {
		t.Fatalf("chat lost data: %+v, %v", got, err)
	}
	if err := s.DeleteChat(chat.ID); err != nil {
		t.Fatal(err)
	}
	if err := s.OrganizeChat(chat.ID, edit); !errors.Is(err, sql.ErrNoRows) {
		t.Fatal(err)
	}
	if h := history(); len(h.Assignments) != 0 || len(h.Categories) != 0 {
		t.Fatal(h)
	}
}

func TestHistorySummaries(t *testing.T) {
	s, cleanup := setupTestStore(t)
	defer cleanup()
	for _, id := range []string{"first", "second"} {
		c := NewChat(id)
		c.Title = "Renamed " + id
		c.Messages = []Message{NewMessage("user", "", &MessageOptions{Attachments: []File{{Filename: "notes.txt", Data: []byte("notes")}}}), NewMessage("assistant", "Read", nil)}
		if id == "second" {
			c.Messages = append(c.Messages, NewMessage("user", "Follow-up", nil), NewMessage("user", "Later request", nil))
		}
		if err := s.SetChat(*c); err != nil {
			t.Fatal(err)
		}
	}
	for id, want := range map[string]string{"first": "", "second": "Follow-up"} {
		row, err := s.ChatSummary(id)
		if err != nil || row.ID != id || row.Title != "Renamed "+id || len(row.Messages) != 1 || row.Messages[0].Content != want || row.Messages[0].UpdatedAt.IsZero() || len(row.Messages[0].Attachments) != 0 {
			t.Fatalf("unexpected summary for %s: %+v (%v)", id, row, err)
		}
	}
	for _, id := range []string{"", "unknown"} {
		if _, err := s.ChatSummary(id); err == nil {
			t.Errorf("unexpected summary for %q", id)
		}
	}
}

func TestHistoryValidation(t *testing.T) {
	s, cleanup := setupTestStore(t)
	defer cleanup()
	for _, name := range []string{" ", "one\ntwo", "a\x00b", strings.Repeat("x", 65)} {
		if err := s.SaveChatCategory(0, name); !errors.Is(err, ErrInvalidHistory) {
			t.Fatalf("name accepted %q: %v", name, err)
		}
	}
	for _, v := range []HistoryView{{}, {Width: 219}, {Width: 481}, {GroupBy: "invalid"}} {
		if err := s.UpdateHistoryView(v); !errors.Is(err, ErrInvalidHistory) {
			t.Fatalf("invalid layout %+v: %v", v, err)
		}
	}
	for _, v := range []HistoryView{{Width: 220, GroupBy: "title"}, {Width: 480, GroupBy: "status"}} {
		if err := s.UpdateHistoryView(v); err != nil {
			t.Fatal(err)
		}
	}
}
