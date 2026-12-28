//go:build windows || darwin

package ui

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui/responses"
)

func TestAttachmentPreviews(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer st.Close()
	handler := (&Server{Store: st, Dev: true}).Handler()
	png := []byte("\x89PNG\r\n\x1a\nimage")
	sound := []byte("RIFF\x0c\x00\x00\x00WAVEdata")
	files := []store.File{
		{Filename: "screen.PNG", Data: png},
		{Filename: "voice.wav", Data: sound},
		{Filename: "notes.txt", Data: bytes.Repeat([]byte("X"), 1<<20)},
		{Filename: "unsafe.jpg", Data: []byte("<html>not an image</html>")},
		{Filename: "mismatch.wav", Data: png},
	}
	chat := store.NewChat("preview")
	chat.Messages = []store.Message{store.NewMessage("user", "Review", &store.MessageOptions{Attachments: files})}
	if err := st.SetChat(*chat); err != nil {
		t.Fatal(err)
	}
	request := func(method, path, body, byteRange string, status int) *httptest.ResponseRecorder {
		t.Helper()
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(method, "/api/v1/chat/"+path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if byteRange != "" {
			req.Header.Set("Range", byteRange)
		}
		handler.ServeHTTP(rec, req)
		if rec.Code != status {
			t.Fatalf("%s %s: got status %d, want %d", method, path, rec.Code, status)
		}
		return rec
	}
	read := func(metadata bool) []store.File {
		t.Helper()
		path := chat.ID
		if metadata {
			path += "?attachments=metadata"
		}
		rec := request("GET", path, "", "", http.StatusOK)
		if metadata && rec.Body.Len() > 4096 {
			t.Fatalf("metadata response unexpectedly large: %d bytes", rec.Body.Len())
		}
		var response responses.ChatResponse
		if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
			t.Fatal(err)
		}
		if len(response.Chat.Messages) != 1 || len(response.Chat.Messages[0].Attachments) != len(files) {
			t.Fatal("incomplete chat")
		}
		return response.Chat.Messages[0].Attachments
	}

	metadata := read(true)
	request("PUT", chat.ID+"/rename", `{"title":"Updated"}`, "", http.StatusOK)
	full := read(false)
	for i, file := range metadata {
		if file.ID <= 0 || file.Filename != files[i].Filename || file.Size != len(files[i].Data) || len(file.Data) != 0 {
			t.Fatalf("incorrect metadata at %d", i)
		}
		if full[i].ID != file.ID || !bytes.Equal(full[i].Data, files[i].Data) {
			t.Fatalf("attachment changed after rename at %d", i)
		}
	}
	path := func(i int) string { return fmt.Sprintf("/media/%d", metadata[i].ID) }
	rec := request("GET", chat.ID+path(0), "", "", http.StatusOK)
	if rec.Header().Get("Content-Type") != "image/png" || rec.Header().Get("X-Content-Type-Options") != "nosniff" ||
		!strings.Contains(rec.Header().Get("Cache-Control"), "no-store") || !bytes.Equal(rec.Body.Bytes(), png) {
		t.Fatal("incorrect image response")
	}
	rec = request("GET", chat.ID+path(1), "", "bytes=0-3", http.StatusPartialContent)
	if rec.Body.String() != "RIFF" || rec.Header().Get("Content-Type") != "audio/wav" {
		t.Fatal("incorrect audio range response")
	}
	request("GET", "unrelated"+path(0), "", "", http.StatusNotFound)
	request("GET", chat.ID+"/media/invalid", "", "", http.StatusNotFound)
	for i := 2; i < len(files); i++ {
		request("GET", chat.ID+path(i), "", "", http.StatusUnsupportedMediaType)
	}
}

func TestResolveEditedAttachments(t *testing.T) {
	original := []store.File{
		{ID: 8, Filename: "same.txt", Data: []byte("one")},
		{ID: 9, Filename: "same.txt", Data: []byte("two")},
	}
	keep := responses.Attachment{ID: 9, Filename: "same.txt"}
	fresh := responses.Attachment{Filename: "same.txt", Data: "dGhyZWU="}
	got, err := resolveAttachments([]responses.Attachment{keep, fresh}, original)
	if err != nil || len(got) != 2 || string(got[0].Data) != "two" || string(got[1].Data) != "three" {
		t.Fatalf("unexpected edited files: %v, %v", got, err)
	}
	legacy := responses.Attachment{Filename: "same.txt"}
	got, err = resolveAttachments([]responses.Attachment{legacy, legacy}, original)
	if err != nil || len(got) != 2 || string(got[0].Data) != "one" || string(got[1].Data) != "two" {
		t.Fatalf("unexpected legacy edit: %v, %v", got, err)
	}
	for _, in := range [][]responses.Attachment{
		{keep, keep},
		{{ID: 4, Filename: "same.txt"}},
		{{ID: 9, Filename: "other.txt"}},
		{{ID: 9, Filename: "same.txt", Data: "YQ=="}},
		{{Filename: "new.txt", Data: "!"}},
	} {
		if _, err := resolveAttachments(in, original); err == nil {
			t.Fatalf("invalid input accepted: %+v", in)
		}
	}
}
