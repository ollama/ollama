package openai

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func imageServer(t *testing.T) *httptest.Server {
	t.Helper()
	png, err := base64.StdEncoding.DecodeString(image)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Like many image hosts, refuse clients that do not identify themselves.
		if !strings.HasPrefix(r.UserAgent(), "ollama/") {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		switch r.URL.Path {
		case "/image.png":
			w.Write(png)
		case "/page.html":
			w.Write([]byte("<html>not an image</html>"))
		case "/huge.png":
			w.Write(png)
			w.Write(bytes.Repeat([]byte{0}, maxImageURLSize))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func TestImageURLResponsesInput(t *testing.T) {
	server := imageServer(t)
	png, _ := base64.StdEncoding.DecodeString(image)

	var req ResponsesRequest
	body := `{"model":"test","input":[{"role":"user","content":[` +
		`{"type":"input_text","text":"Compare these."},` +
		`{"type":"input_image","image_url":"` + server.URL + `/image.png"},` +
		`{"type":"input_image","image_url":"` + prefix + image + `"}]}]}`
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	chat, err := FromResponsesRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	images := chat.Messages[0].Images
	if len(images) != 2 || !bytes.Equal(images[0], png) || !bytes.Equal(images[1], png) {
		t.Fatalf("expected the URL and base64 images, got %d images", len(images))
	}
}

func TestImageURLChatCompletions(t *testing.T) {
	server := imageServer(t)
	png, _ := base64.StdEncoding.DecodeString(image)

	chat, err := FromChatRequest(ChatCompletionRequest{
		Model: "test",
		Messages: []Message{{Role: "user", Content: []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": server.URL + "/image.png"}},
		}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(chat.Messages) != 1 || len(chat.Messages[0].Images) != 1 || !bytes.Equal(chat.Messages[0].Images[0], png) {
		t.Fatalf("unexpected messages: %+v", chat.Messages)
	}
}

func TestImageURLErrors(t *testing.T) {
	server := imageServer(t)
	for path, want := range map[string]string{
		"/missing.png": "status 404",
		"/page.html":   "jpeg, png or webp",
		"/huge.png":    "exceeds the 20 MiB limit",
	} {
		if _, err := decodeImageURL(server.URL + path); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got error %v, want %q", path, err, want)
		}
	}
	if _, err := decodeImageURL("http://127.0.0.1:1/unreachable.png"); err == nil || !strings.Contains(err.Error(), "failed to download image") {
		t.Errorf("unreachable: got error %v", err)
	}
}
