//go:build windows || darwin

package ui

import (
	"database/sql"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/types/not"
)

func historyResult(w http.ResponseWriter, err error) error {
	switch {
	case errors.Is(err, store.ErrCategoryExists):
		return desktopError(w, http.StatusConflict, "A category with this name already exists.")
	case errors.Is(err, store.ErrInvalidHistory):
		return desktopError(w, http.StatusBadRequest, "Check the name, status or sidebar settings.")
	case errors.Is(err, sql.ErrNoRows), errors.Is(err, not.Found):
		return desktopError(w, http.StatusNotFound, "This chat or category no longer exists.")
	case err != nil:
		return err
	default:
		w.WriteHeader(http.StatusNoContent)
		return nil
	}
}

func (s *Server) chatHistory(w http.ResponseWriter, r *http.Request) error {
	if r.Method == http.MethodPatch {
		var view store.HistoryView
		if status := decodeDesktopJSON(w, r, &view, 512); status != 0 {
			return desktopError(w, status, "Invalid sidebar settings.")
		}
		return historyResult(w, s.Store.UpdateHistoryView(view))
	}
	history, err := s.Store.ChatHistory()
	if err != nil {
		return err
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(history)
}

func (s *Server) chatCategory(w http.ResponseWriter, r *http.Request) error {
	var id int64
	if r.Method != http.MethodPost {
		var err error
		id, err = strconv.ParseInt(r.PathValue("id"), 10, 64)
		if err != nil || id < 1 {
			return desktopError(w, http.StatusBadRequest, "Invalid category.")
		}
	}
	if r.Method == http.MethodDelete {
		return historyResult(w, s.Store.DeleteChatCategory(id))
	}
	var category struct {
		Name string `json:"name"`
	}
	if status := decodeDesktopJSON(w, r, &category, 1024); status != 0 {
		return desktopError(w, status, "Invalid category name.")
	}
	return historyResult(w, s.Store.SaveChatCategory(id, category.Name))
}

func (s *Server) organizeChat(w http.ResponseWriter, r *http.Request) error {
	var edit struct {
		CategoryID  *int64  `json:"categoryId"`
		Status      *string `json:"status"`
		NewCategory *string `json:"newCategory"`
		Title       *string `json:"title"`
	}
	if status := decodeDesktopJSON(w, r, &edit, 4096); status != 0 {
		return desktopError(w, status, "Invalid chat details.")
	}
	if edit.CategoryID == nil || edit.Status == nil {
		return desktopError(w, http.StatusBadRequest, "Select a category and status.")
	}
	return historyResult(w, s.Store.OrganizeChat(r.PathValue("id"), store.ChatEdit{
		ChatAssignment: store.ChatAssignment{CategoryID: *edit.CategoryID, Status: *edit.Status},
		NewCategory:    edit.NewCategory,
		Title:          edit.Title,
	}))
}
