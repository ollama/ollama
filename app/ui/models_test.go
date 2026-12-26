//go:build windows || darwin

package ui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/catalog"
)

// A model that isn't listed is found by its whole name, to download and in the
// cloud, and it's listed while it's in use.
func TestLookUp(t *testing.T) {
	have := map[string]string{
		"library/gemma4/manifests/31b":          `{"config":{"digest":"chats"},"layers":[{"size":18000000000},{"size":2000000000}]}`,
		"library/gemma4/manifests/31b-cloud":    `{"config":{"digest":"chats"},"layers":[]}`,
		"library/gemma4/manifests/latest":       `{"config":{"digest":"chats"},"layers":[{"size":9000000}]}`,
		"library/kimi-k3.1-pro/manifests/cloud": `{"config":{"digest":"chats"},"layers":[]}`,
		"library/huge/manifests/latest":         `{"config":{"digest":"chats"},"layers":[{"size":9000000000000000}]}`,
		"library/huge/manifests/cloud":          `{"config":{"digest":"chats"},"layers":[]}`,
		"alex/draw/manifests/latest":            `{"config":{"digest":"draws"},"layers":[{"size":9000000}]}`,
		"library/gemma4/blobs/chats":            `{"capabilities":["completion"]}`,
		"alex/draw/blobs/draws":                 `{"capabilities":["image"]}`,
	}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if body, ok := have[strings.TrimPrefix(r.URL.Path, "/v2/")]; ok {
			fmt.Fprint(w, body)
		} else if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[]}`)
		} else {
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	was := OllamaDotCom
	OllamaDotCom = ts.URL
	defer func() { OllamaDotCom = was }()
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	find := func(text string) string {
		var names []string
		for _, m := range handle[ModelList](t, s, "model.list", nil).Models {
			if m.Installed || m.Name != "fake" {
				t.Errorf("listed %+v, not just the model in use", m)
			}
		}
		for _, m := range handle[[]struct{ Name string }](t, s, "model.find", map[string]string{"text": text}) {
			names = append(names, m.Name)
		}
		return strings.Join(names, " ")
	}
	for text, want := range map[string]string{
		"gemma4:31b-cloud":                  "gemma4:31b-cloud gemma4:31b",
		"ollama run gemma4:31b-cloud":       "gemma4:31b-cloud gemma4:31b",
		"https://ollama.com/library/gemma4": "gemma4",
		"gemma4:latest":                     "gemma4",
		"kimi-k3.1-pro":                     "kimi-k3.1-pro:cloud",
		"huge":                              "huge:cloud huge",
		"alex/draw":                         "",
		"nothere":                           "",
		"what is this?":                     "",
		"":                                  "",
	} {
		if got := find(text); got != want {
			t.Errorf("find(%q) = %q, want %q", text, got, want)
		}
	}
	if err := s.Store.SetCloudEnabled(false); err != nil {
		t.Fatal(err)
	}
	if got := find("gemma4:31b-cloud"); got != "gemma4:31b" {
		t.Errorf("with the cloud off, found %q", got)
	}
	OllamaDotCom = "http://127.0.0.1:1"
	if _, err := s.lookUp(t.Context(), "gemma4"); err == nil || err.Error() != "couldn't reach ollama.com" {
		t.Errorf("offline: %v", err)
	}
}

// Ollama's thinking values become efforts: off, on, or the model's levels.
func TestEffort(t *testing.T) {
	for _, tt := range []struct {
		value any
		want  string
	}{
		{true, "on"},
		{false, "off"},
		{"none", "off"},
		{"high", "high"},
		{"xhigh", "xhigh"},
		{"turbo", "turbo"},
		{nil, ""},
		{3, ""},
	} {
		if got := effort(tt.value); got != tt.want {
			t.Errorf("effort(%v) = %q, want %q", tt.value, got, tt.want)
		}
	}
}

// A picture ollama.com names by its path is on ollama.com.
func TestAvatar(t *testing.T) {
	for in, want := range map[string]string{
		"":                           "",
		"/avatars/jm.png":            OllamaDotCom + "/avatars/jm.png",
		"avatars/jm.png":             OllamaDotCom + "/avatars/jm.png",
		"https://cdn.example/jm.png": "https://cdn.example/jm.png",
	} {
		if got := avatar(in); got != want {
			t.Errorf("avatar(%q) = %q, want %q", in, got, want)
		}
	}
}

// Auto works with a model in the cloud, and with one here that's loaded with
// enough context to review its own calls.
func TestAuto(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, tt := range []struct {
		model  string
		loaded int64
		want   bool
	}{
		{"glm-5.4:cloud", 0, true},
		{"fake", 128 << 10, true},
		{"fake", 64 << 10, false},
		{"fake", 0, false},
	} {
		fake.loaded.Store(tt.loaded)
		if got := handle[Efforts](t, s, "model.efforts", map[string]string{"model": tt.model}).Auto; got != tt.want {
			t.Errorf("%s with %d tokens: Auto = %v, want %v", tt.model, tt.loaded, got, tt.want)
		}
	}
}

// A model's title for a session loses its quotes, label and period.
func TestCleanName(t *testing.T) {
	for in, want := range map[string]string{
		"Planning a Lisbon trip":                   "Planning a Lisbon trip",
		"\"Don Toliver's NITROUS.\"\nmore":         "Don Toliver's NITROUS",
		"Title: **Fixing the checkout bug**":       "Fixing the checkout bug",
		"The newest is **v0.40.25**, with `tools`": "The newest is v0.40.25, with tools",
		"  ": "",
		"{\n  \"title\": \"Lisbon in spring\"\n}":         "Lisbon in spring",
		"```json\n{\"title\": \"Lisbon in spring\"}\n```": "Lisbon in spring",
		"{\"title\": \"A long weekend in Lisb":            "A long weekend in Lisb",
		"```\nLisbon in spring\n```":                      "Lisbon in spring",
		"{\n}":                                            "",
		"None\n\nWait, let me reconsider":                 "None",
		strings.Repeat("word ", 20):                       strings.TrimSpace(strings.Repeat("word ", 20))[:48],
	} {
		if got := cleanName(in); got != want {
			t.Errorf("cleanName(%q) = %q, want %q", in, got, want)
		}
	}
}

// The Models page has each model downloaded here once, also ones that can't
// chat, and can remove them.
func TestModelsHere(t *testing.T) {
	deleted := make(chan string, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			fmt.Fprint(w, `{"models":[{"name":"small:latest","size":2000,"digest":"a"},{"name":"embed:latest","size":3000,"digest":"b","capabilities":["embedding"]},{"name":"small:4b","size":2000,"digest":"a"},{"name":"big:cloud","remote_host":"https://ollama.com","size":5,"digest":"c"}]}`)
		case "/api/delete":
			var req struct{ Model string }
			json.NewDecoder(r.Body).Decode(&req)
			deleted <- req.Model
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	var got []string
	for _, m := range handle[[]catalog.Model](t, s, "model.here", nil) {
		got = append(got, fmt.Sprintf("%s %d %v", m.Name, m.Size, m.Also))
	}
	if want := "embed 3000 [], small:4b 2000 [small]"; strings.Join(got, ", ") != want {
		t.Errorf("here = %v, want %s", got, want)
	}
	handle[any](t, s, "model.delete", map[string]string{"model": "small"})
	if name := <-deleted; name != "small" {
		t.Errorf("deleted %q", name)
	}
}
