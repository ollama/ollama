//go:build windows || darwin

package ui

import (
	"bytes"
	"database/sql"
	"encoding/base64"
	"errors"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
)

// Keep the message list small. Browsing history needs file names and byte
// counts, and only visible media need the bytes for a preview.
func (s *Server) chatMedia(w http.ResponseWriter, r *http.Request) error {
	w.Header().Set("Cache-Control", "private, no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Security-Policy", "default-src 'none'; sandbox")
	if !s.Dev {
		w.Header().Set("Cross-Origin-Resource-Policy", "same-origin")
	}
	id, err := strconv.ParseInt(r.PathValue("attachment"), 10, 64)
	if err != nil || id <= 0 {
		return desktopError(w, http.StatusNotFound, "No such attachment.")
	}
	file, err := s.Store.ChatAttachment(r.Context(), r.PathValue("id"), id)
	if errors.Is(err, sql.ErrNoRows) {
		return desktopError(w, http.StatusNotFound, "No such attachment.")
	}
	if err != nil {
		return err
	}

	contentType := http.DetectContentType(file.Data)
	if contentType == "audio/wave" {
		contentType = "audio/wav"
	}
	ext := strings.ToLower(filepath.Ext(file.Filename))
	allowed := map[string]string{
		".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
		".gif": "image/gif", ".webp": "image/webp", ".wav": "audio/wav",
	}
	if allowed[ext] != contentType {
		return desktopError(w, http.StatusUnsupportedMediaType, "Unsupported preview.")
	}
	w.Header().Set("Content-Type", contentType)
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(file.Data))
	return nil
}

// An edit can keep two distinct files with the same name, or remove just
// one of them. Older clients without IDs keep matching in original order.
func resolveAttachments(in []responses.Attachment, original []store.File) ([]store.File, error) {
	out := make([]store.File, 0, len(in))
	used := make([]bool, len(original))
	for _, item := range in {
		if item.Data != "" {
			data, err := base64.StdEncoding.DecodeString(item.Data)
			if err != nil || item.ID != 0 {
				return nil, errors.New("Couldn’t read this attachment. Reattach it and try again.")
			}
			out = append(out, store.File{Filename: item.Filename, Data: data})
			continue
		}
		found := false
		for i, file := range original {
			if used[i] || item.Filename != file.Filename || item.ID != 0 && item.ID != file.ID {
				continue
			}
			out = append(out, file)
			used[i], found = true, true
			break
		}
		if !found {
			return nil, errors.New("This attachment is no longer available. Reopen the conversation and try again.")
		}
	}
	return out, nil
}
