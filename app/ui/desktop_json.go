//go:build windows || darwin

package ui

import (
	"encoding/json"
	"io"
	"mime"
	"net/http"
)

func desktopError(w http.ResponseWriter, status int, message string) error {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	return json.NewEncoder(w).Encode(map[string]string{"error": message})
}

func decodeDesktopJSON(w http.ResponseWriter, r *http.Request, target any, maxBytes int64) int {
	media, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if media != "application/json" {
		return http.StatusUnsupportedMediaType
	}
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBytes))
	decoder.DisallowUnknownFields()
	if decoder.Decode(target) != nil || decoder.Decode(&struct{}{}) != io.EOF {
		return http.StatusBadRequest
	}
	return 0
}
