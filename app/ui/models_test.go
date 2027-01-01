//go:build windows || darwin

package ui

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/version"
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
		if !strings.HasPrefix(r.UserAgent(), "ollama/"+version.Version+" (") || !strings.Contains(r.UserAgent(), " app/"+version.Version+" ") {
			t.Errorf("%s is asked for as %q", r.URL.Path, r.UserAgent())
		}
		if r.Method == http.MethodGet && strings.Contains(r.URL.Path, "/manifests/") {
			t.Errorf("%s is read as if to pull it", r.URL.Path)
		}
		// A manifest's digest is its tag here.
		w.Header().Set("Ollama-Content-Digest", path.Base(r.URL.Path))
		if body, ok := have[strings.Replace(strings.TrimPrefix(r.URL.Path, "/v2/"), "/blobs/sha256:", "/manifests/", 1)]; ok {
			fmt.Fprint(w, body)
		} else if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[{"name":"mine:latest","size":1000},{"name":"remote:latest","remote_host":"https://ollama.com"}]}`)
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
			if m.Name == "mine" || m.Name == "remote" {
				continue
			}
			if m.Installed || !m.Recommended && m.Name != "fake" {
				t.Errorf("listed %+v, besides the recommended models and the one in use", m)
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
		"huge":                              "huge huge:cloud",
		"huge:local":                        "huge:local",
		"gemma4:31b:local":                  "gemma4:31b:local",
		"mine:local":                        "mine:local",
		"remote:local":                      "",
		"kimi-k3.1-pro:local":               "",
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

// Auto works with a model in the cloud, or one here with enough parameters
// and allocated context to review its own calls.
func TestAuto(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, tt := range []struct {
		model      string
		loaded     int64
		parameters int64
		want       bool
	}{
		{"glm-5.4:cloud", 0, 0, true},
		{"cloud/fake", 0, 32e9, false},
		{"fake", 128 << 10, 32e9, true},
		{"fake", 128 << 10, 5.2e9, false},
		{"fake", 64 << 10, 32e9, false},
		{"fake", 0, 32e9, false},
	} {
		fake.loaded.Store(tt.loaded)
		fake.parameters.Store(tt.parameters)
		if got := handle[Efforts](t, s, "model.efforts", map[string]string{"model": tt.model}).Auto; got != tt.want {
			t.Errorf("%s with %d tokens and %d parameters: Auto = %v, want %v", tt.model, tt.loaded, tt.parameters, got, tt.want)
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
		"{\n  \"title\": \"Lisbon in spring\"\n}":                         "Lisbon in spring",
		"```json\n{\"title\": \"Lisbon in spring\"}\n```":                 "Lisbon in spring",
		"{\"title\": \"A long weekend in Lisb":                            "A long weekend in Lisb",
		"```\nLisbon in spring\n```":                                      "Lisbon in spring",
		"{\n}":                                                            "",
		"None\n\nWait, let me reconsider":                                 "None",
		"I need to respond to the user. They said they don't have either": "",
		"Introduction to C#":                                              "Introduction to C#",
		".NET dependency injection.":                                      ".NET dependency injection",
		"# .NET basics":                                                   ".NET basics",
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

// TestDownload checks a chat downloads a model that isn't here as part of its
// reply, which stopping it stops, and so does a message for another model.
func TestDownload(t *testing.T) {
	var here atomic.Bool
	var asked []string
	var mu sync.Mutex
	pulling, stopped, finish := make(chan bool, 5), make(chan bool, 5), make(chan string, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		json.NewDecoder(r.Body).Decode(&req)
		switch {
		case r.URL.Path == "/":
		case r.URL.Path == "/api/pull":
			if req.Model != "big" {
				t.Errorf("pulling %q, want the installed name big", req.Model)
			}
			fmt.Fprintln(w, `{"status":"pulling","digest":"sha256:a","total":100,"completed":40}`)
			w.(http.Flusher).Flush()
			pulling <- true
			select {
			case last := <-finish:
				here.Store(strings.Contains(last, "success"))
				fmt.Fprintln(w, last)
			case <-r.Context().Done():
				stopped <- true
			}
		case r.URL.Path != "/api/chat" && r.URL.Path != "/api/show":
			http.NotFound(w, r)
		case (req.Model == "big" || req.Model == "big:local") && !here.Load():
			w.WriteHeader(http.StatusNotFound)
			fmt.Fprint(w, `{"error":"model 'big' not found"}`)
		case r.URL.Path == "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		default:
			if n := len(req.Messages); n > 0 && req.Messages[0].Content != namePrompt {
				mu.Lock()
				asked = append(asked, req.Model+": "+req.Messages[n-1].Content)
				mu.Unlock()
			}
			fmt.Fprintf(w, `{"model":%q,"message":{"role":"assistant","content":"Hello."},"done":true,"done_reason":"stop"}`+"\n", req.Model)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	was := OllamaDotCom
	OllamaDotCom = ts.URL
	defer func() { OllamaDotCom = was }()
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	c := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": c.ID}
	send := func(text, model string) {
		handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": text, "model": model})
	}
	downloading := func(id string) bool {
		return handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Chat.Downloading
	}

	send("one", "big")
	<-pulling
	if !downloading(c.ID) {
		t.Error("it doesn't say it's downloading")
	}
	handle[any](t, s, "chat.stop", id)
	<-stopped

	// Two chats share one download, even when one explicitly asks for
	// :local. Stopping the first leaves the other running locally.
	send("two", "big")
	<-pulling
	other := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": other.ID, "text": "also", "model": "big:local"})
	for !downloading(other.ID) {
		time.Sleep(time.Millisecond)
	}
	send("three", "fake")
	waitDone(t, s, c.ID)
	finish <- `{"status":"success"}`
	waitDone(t, s, other.ID)
	send("four", "big")
	waitDone(t, s, c.ID)
	mu.Lock()
	if got := strings.Join(asked, ", "); got != "fake: three, big:local: also, big: four" {
		t.Errorf("the models were asked %q", got)
	}
	mu.Unlock()

	// It says why one that couldn't be downloaded couldn't.
	here.Store(false)
	finish <- `{"error":"pull model manifest: file does not exist"}`
	send("five", "big")
	b := waitFor(t, s, c.ID, func(b Block) bool { return b.Kind == "error" })
	if b.Problem == nil || b.Text != "Couldn't download big. There's no model by that name." {
		t.Errorf("it says %q, %+v", b.Text, b.Problem)
	}
}

// TestStoppedEarly checks what's stopped before a model had it, as it downloads
// or loads, is heard by no other later, to answer or to name the chat, whether the
// person stopped it, or the app quit or crashed. What a model had begun on is.
func TestStoppedEarly(t *testing.T) {
	var mu sync.Mutex
	var asked []string
	stuck := make(chan bool, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &req)
		switch {
		case r.URL.Path == "/api/pull":
			stuck <- true
			<-r.Context().Done()
		case req.Model == "big":
			w.WriteHeader(http.StatusNotFound)
			fmt.Fprint(w, `{"error":"model 'big' not found"}`)
		case r.URL.Path == "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		case r.URL.Path == "/api/chat" && len(req.Messages) == 0:
			if req.Model == "slow" {
				stuck <- true
				<-r.Context().Done()
			}
			fmt.Fprintln(w, `{"done":true}`)
		case r.URL.Path == "/api/chat":
			mu.Lock()
			asked = append(asked, string(body))
			mu.Unlock()
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"Hello."},"done":false}`)
			w.(http.Flusher).Flush()
			if strings.HasSuffix(req.Messages[len(req.Messages)-1].Content, "keep going") {
				<-r.Context().Done()
				return
			}
			fmt.Fprintln(w, `{"done":true,"done_reason":"stop"}`)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	was := OllamaDotCom
	OllamaDotCom = ts.URL
	defer func() { OllamaDotCom = was }()
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	for _, how := range []string{"stopped", "stopped, and started again", "quit", "crashed"} {
		for _, model := range []string{"big", "slow", "small"} {
			begun := model == "small"
			mu.Lock()
			asked = nil
			mu.Unlock()
			id := handle[Summary](t, s, "chat.new", nil).ID
			s.chats.mu.Lock()
			s.chats.views[id].news = []news{{text: "A command ended."}}
			s.chats.mu.Unlock()
			send := func(text, model string, files ...upload) {
				handle[any](t, s, "chat.send", map[string]any{"id": id, "text": text, "model": model, "files": files})
			}
			send("my secret: keep going", model, upload{Name: "a.txt", Data: base64.StdEncoding.EncodeToString([]byte("the password"))})
			if begun {
				waitFor(t, s, id, func(b Block) bool { return b.Kind == "text" })
			} else {
				<-stuck
			}
			if strings.HasPrefix(how, "stopped") {
				handle[any](t, s, "chat.stop", map[string]string{"id": id})
				waitFor(t, s, id, func(b Block) bool { return b.Kind == "end" })
			}
			if model != "big" {
				block := handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Blocks[0].ID
				if req, err := s.chats.request(t.Context(), id, block, Prefs{}); err != nil || !strings.Contains(req.Messages[len(req.Messages)-1].Content, "secret") {
					t.Errorf("stopped with %s, its request is %+v, %v", model, req, err)
				}
			}
			switch how {
			case "crashed":
				s.history.flush()
				defer s.Close()
				s = newServer(t, db)
			case "quit", "stopped, and started again":
				s.Close()
				s = newServer(t, db)
			}
			send("hello there", "other:cloud")
			waitDone(t, s, id)
			for deadline := time.Now().Add(5 * time.Second); handle[Snapshot](t, s, "chat.open", map[string]string{"id": id}).Chat.Naming && time.Now().Before(deadline); {
				time.Sleep(10 * time.Millisecond)
			}
			mu.Lock()
			heard := strings.Join(asked, "\n")
			for _, req := range asked {
				if strings.Contains(req, `"model":"other:cloud"`) && strings.Contains(req, "secret") != begun {
					t.Errorf("%s with %s: another model was sent %s", how, model, req)
				}
			}
			if how == "stopped" && !strings.Contains(heard, "A command ended.") {
				t.Errorf("stopped with %s: no model heard the news in %s", model, heard)
			}
			mu.Unlock()
		}
	}
}

// TestTurnedOff checks what's turned off while a message's files are read, or as it
// waits for its model to download, doesn't come with its reply, and that outside
// agent mode, the model isn't told where the files are, then or later.
func TestTurnedOff(t *testing.T) {
	var here atomic.Bool
	asked := make(chan api.ChatRequest, 1)
	pulling, finish := make(chan bool), make(chan bool)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		json.NewDecoder(r.Body).Decode(&req)
		switch {
		case r.URL.Path == "/":
		case r.URL.Path == "/api/pull":
			pulling <- true
			select {
			case <-finish:
				here.Store(true)
				fmt.Fprintln(w, `{"status":"success"}`)
			case <-r.Context().Done():
			}
		case !here.Load():
			http.NotFound(w, r)
		case r.URL.Path == "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion","tools"],"model_info":{"general.architecture":"fake","fake.context_length":32768}}`)
		case r.URL.Path == "/api/chat" && len(req.Messages) == 0:
			fmt.Fprintln(w, `{"done":true}`)
		case r.URL.Path == "/api/chat":
			if req.Messages[0].Content != namePrompt {
				asked <- req
			}
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"Hello."},"done":true,"done_reason":"stop"}`)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	was := OllamaDotCom
	OllamaDotCom = ts.URL
	defer func() { OllamaDotCom = was }()
	dir := t.TempDir()
	put(t, filepath.Join(dir, "notes.txt"), "buy milk")
	put(t, filepath.Join(dir, "data.zip"), "PK\x03\x04")
	for _, when := range []string{"never", "as it downloads", "as its files are read"} {
		off, early := when != "never", when == "as its files are read"
		here.Store(false)
		s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
		defer s.Close()
		p := handle[State](t, s, "app.state", nil).Prefs
		p.WebSearch = true
		handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
		c := handle[Summary](t, s, "chat.new", nil)
		files := []upload{{Path: filepath.Join(dir, "notes.txt")}, {Path: filepath.Join(dir, "data.zip")}}
		turnOff := func() {
			if off {
				p.Agent, p.WebSearch = false, false
				handle[any](t, s, "prefs.set", map[string]any{"prefs": p})
			}
		}
		if early {
			// As if its files took a while to read.
			was := s.prefs(t.Context())
			attached, err := s.attach(true, files)
			if err != nil {
				t.Fatal(err)
			}
			turnOff()
			if err := s.chats.send(c.ID, message{"hi", attached}, was); err != nil {
				t.Fatal(err)
			}
		} else {
			handle[any](t, s, "chat.send", map[string]any{"id": c.ID, "text": "hi", "files": files})
		}
		<-pulling
		if !early {
			turnOff()
		}
		finish <- true
		req := <-asked
		if n := len(req.Tools); (n == 0) != off {
			t.Errorf("turned off %s, the model has %d tools", when, n)
		}
		waitDone(t, s, c.ID)
		block := handle[Snapshot](t, s, "chat.open", map[string]string{"id": c.ID}).Blocks[0].ID
		later, err := s.chats.request(t.Context(), c.ID, block, p)
		if err != nil {
			t.Fatal(err)
		}
		for _, msg := range []api.Message{req.Messages[len(req.Messages)-1], later.Messages[len(later.Messages)-1]} {
			if !strings.Contains(msg.Content, "buy milk") || strings.Contains(msg.Content, dir) == off || strings.Contains(msg.Content, "data.zip, which can't be read") != off {
				t.Errorf("turned off %s, the model gets %q", when, msg.Content)
			}
		}
	}
}

// TestProblems checks what can't be answered says so at once, with nothing sent
// for someone who isn't signed in.
func TestProblems(t *testing.T) {
	var asked atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		case "/api/chat":
			var req api.ChatRequest
			json.NewDecoder(r.Body).Decode(&req)
			if len(req.Messages) == 0 {
				fmt.Fprintln(w, `{"done":true}`)
				return
			}
			asked.Add(1)
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprint(w, `{"error":"Add usage credits or subscribe and save up to 66%"}`)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, tt := range []struct {
		model, file, want string
		out               bool
		asked             int32
	}{
		{"glm-5.4:cloud", "", "Sign in to use glm-5.4. An account is free. Cloud models require a plan or usage credits.", true, 0},
		{"glm-5.4:cloud", "", "glm-5.4 requires a plan or usage credits.", false, 1},
		{"fake", tiny, "fake can't see images.", true, 0},
	} {
		s.signedOut.Store(tt.out)
		asked.Store(0)
		c := handle[Summary](t, s, "chat.new", nil)
		args := map[string]any{"id": c.ID, "text": "hi", "model": tt.model}
		if tt.file != "" {
			args["files"] = []upload{{Name: "a.gif", Data: tt.file}}
		}
		handle[any](t, s, "chat.send", args)
		b := waitFor(t, s, c.ID, func(b Block) bool { return b.Kind == "error" })
		if b.Text != tt.want || asked.Load() != tt.asked {
			t.Errorf("%s says %q after asking %d times, want %q after %d", tt.model, b.Text, asked.Load(), tt.want, tt.asked)
		}
	}
}

// tiny is an image of one pixel.
const tiny = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

// Even on a computer with little memory, only a saved choice starts in the cloud.
func TestFirstModelWithoutCloud(t *testing.T) {
	var here string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			fmt.Fprintf(w, `{"models":[%s]}`, here)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	s.fits.Store(&catalog.Room{Bytes: 3e9})
	settings, _ := s.Store.Settings()
	for _, tt := range []struct{ here, saved, off, want string }{
		{off: "", want: ""},
		{off: "", want: "glm-5.4:cloud", saved: "glm-5.4:cloud"},
		{off: "1", want: "gemma4:e2b"},
		{off: "1", want: "gemma4:e2b", saved: "glm-5.4:cloud"},
		{off: "", want: "tiny", here: `{"name":"tiny:latest","size":2000000000}`},
		{off: "1", want: "tiny", here: `{"name":"tiny:latest","size":2000000000}`},
	} {
		here = tt.here
		settings.SelectedModel = tt.saved
		s.Store.SetSettings(settings)
		t.Setenv("OLLAMA_NO_CLOUD", tt.off)
		got := s.prefs(t.Context()).Model
		if catalog.Said(got) != catalog.Said(tt.want) || catalog.IsCloud(got) != catalog.IsCloud(tt.want) {
			t.Errorf("with OLLAMA_NO_CLOUD=%s and %q here, the model = %q, want %q", tt.off, tt.here, got, tt.want)
		}
		if got == "" {
			c := handle[Summary](t, s, "chat.new", nil)
			if err := s.send(t.Context(), c.ID, "private", nil, "", ""); err == nil {
				t.Fatal("sent a message before a model was chosen")
			}
			continue
		}
		list := handle[ModelList](t, s, "model.list", nil).Models
		if !slices.ContainsFunc(list, func(m catalog.Model) bool { return m.Name == got }) {
			t.Errorf("with OLLAMA_NO_CLOUD=%s and %q here, %q isn't listed", tt.off, tt.here, got)
		}
	}
}

// A local namespace named cloud is part of the model's name, even for
// models that also exist in Ollama Cloud.
func TestLocalCloudNamespace(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, name := range []string{"cloud/gpt-oss:20b", "gpt-oss:120b:local"} {
		id := handle[Summary](t, s, "chat.new", nil).ID
		handle[any](t, s, "chat.send", map[string]any{
			"id": id, "text": "summarize", "model": name,
			"files": []upload{{Name: "notes.txt", Data: base64.StdEncoding.EncodeToString([]byte("private notes"))}},
		})
		snap := waitDone(t, s, id)
		var req api.ChatRequest
		got := fake.last()
		if err := json.Unmarshal([]byte(got), &req); err != nil {
			t.Fatal(err)
		}
		if !snap.Chat.Local || snap.Chat.Model != name || req.Model != name || !strings.Contains(got, "private notes") {
			t.Fatalf("displayed %q, sent %s", snap.Chat.Model, got)
		}
	}
}

// A chat with an attachment stays on its own model after another chat
// picks a cloud model, including when opened from history.
func TestChatModel(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	id := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]any{
		"id": id, "text": "first", "model": "fake",
		"files": []upload{{Name: "notes.txt", Data: base64.StdEncoding.EncodeToString([]byte("private notes"))}},
	})
	waitDone(t, s, id)
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]string{"model": "other:cloud"}})
	other := handle[Summary](t, s, "chat.new", nil)
	if other.Model != "other:cloud" {
		t.Fatalf("new chat model = %q", other.Model)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": other.ID, "text": "second"})
	waitDone(t, s, other.ID)
	for _, restart := range []bool{false, true} {
		if restart {
			s.Close()
			again, err := New(t.Context(), NewClient(), s.Store, Host{})
			if err != nil {
				t.Fatal(err)
			}
			s = again
		}
		handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "continue"})
		waitDone(t, s, id)
		var req api.ChatRequest
		got := fake.last()
		if err := json.Unmarshal([]byte(got), &req); err != nil {
			t.Fatal(err)
		}
		if req.Model != "fake" || !strings.Contains(got, "private notes") {
			t.Fatalf("restart %v: expected the attachment on fake, got %s", restart, got)
		}
	}
}

// An edit sends the original files to the model picked for the edit, even
// if another model has been saved by the time it gets here.
func TestEditModel(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	id := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]any{
		"id": id, "text": "first",
		"files": []upload{{Name: "notes.txt", Data: base64.StdEncoding.EncodeToString([]byte("private notes"))}},
	})
	block := waitDone(t, s, id).Blocks[0]
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]string{"model": "other:cloud"}})
	handle[any](t, s, "chat.edit", map[string]string{"id": id, "block": block.ID, "text": "edited", "model": "other-local"})
	waitDone(t, s, id)

	var req api.ChatRequest
	if err := json.Unmarshal([]byte(fake.last()), &req); err != nil {
		t.Fatal(err)
	}
	last := req.Messages[len(req.Messages)-1]
	if req.Model != "other-local" || !strings.Contains(last.Content, "private notes") || !strings.Contains(last.Content, "edited") {
		t.Errorf("%q heard %q, want the edit and its file on other-local", req.Model, last.Content)
	}
}

// TestCloudOff checks that with the cloud off, messages go to a model here, even
// ones for the model in the cloud that was chosen, which is still the one chosen
// once it's back on, whatever else has changed.
func TestCloudOff(t *testing.T) {
	asked := make(chan string, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		json.NewDecoder(r.Body).Decode(&req)
		switch {
		case r.URL.Path == "/api/tags":
			fmt.Fprint(w, `{"models":[{"name":"tiny:latest","size":2000000000}]}`)
		case r.URL.Path == "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		case r.URL.Path == "/api/chat":
			if len(req.Messages) > 0 && req.Messages[0].Content != namePrompt {
				asked <- req.Model
			}
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"Hello."},"done":true,"done_reason":"stop"}`)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	set := func(prefs map[string]any) string {
		return handle[State](t, s, "prefs.set", map[string]any{"prefs": prefs}).Prefs.Model
	}
	set(map[string]any{"model": "glm-5.4:cloud"})
	for _, on := range []bool{false, true} {
		o := handle[Ollama](t, s, "ollama.get", nil)
		o.Cloud = on
		handle[any](t, s, "ollama.set", map[string]any{"ollama": o})
		want := map[bool]string{false: "tiny", true: "glm-5.4:cloud"}[on]
		if got := set(map[string]any{"developer": true}); got != want {
			t.Errorf("with cloud %v, the model is %q, want %q", on, got, want)
		}
		c := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "hi", "model": "glm-5.4:cloud"})
		if got := <-asked; got != want {
			t.Errorf("with cloud %v, %q was asked, want %q", on, got, want)
		}
		waitDone(t, s, c.ID)
	}
}

// TestCloudOffAccount checks that with the cloud off, who's signed in is looked
// up only where it shows.
func TestCloudOffAccount(t *testing.T) {
	asked := make(chan bool, 10)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/me" {
			asked <- true
		}
		fmt.Fprint(w, `{"models":[]}`)
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	for _, tt := range []struct {
		cloud, look bool
		want        int
	}{
		{true, false, 1},
		{false, false, 0},
		{false, true, 1},
	} {
		if err := s.Store.SetCloudEnabled(tt.cloud); err != nil {
			t.Fatal(err)
		}
		args, _ := json.Marshal(map[string]bool{"look": tt.look})
		s.Handle(t.Context(), "account", args)
		if got := len(asked); got != tt.want {
			t.Errorf("cloud %v, looking %v: asked %d times, want %d", tt.cloud, tt.look, got, tt.want)
		}
		for len(asked) > 0 {
			<-asked
		}
	}
}

// TestLateLog checks that what this computer has room for is looked up again if
// Ollama hadn't logged it yet.
func TestLateLog(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"models":[]}`)
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	s.fits.Store(nil)
	was := logged
	defer func() { logged = was }()
	recommends := func(name string) bool {
		for _, m := range handle[ModelList](t, s, "model.list", nil).Models {
			if m.Name == name {
				return true
			}
		}
		return false
	}
	logged = func(context.Context) (*server.InferenceInfo, error) { return nil, errors.New("timeout") }
	if !recommends("mistral-5-nano") {
		t.Error("before it's known, a big model isn't recommended")
	}
	logged = func(context.Context) (*server.InferenceInfo, error) {
		return &server.InferenceInfo{Computes: []server.InferenceCompute{{Library: "CUDA", VRAM: "12.0 GiB"}}}, nil
	}
	if recommends("mistral-5-nano") || !recommends("gemma4:12b") {
		t.Error("with 12 GB, the models recommended don't fit it")
	}
}

func TestRoom(t *testing.T) {
	for _, tt := range []struct {
		logged []server.InferenceCompute
		want   catalog.Room
	}{
		{[]server.InferenceCompute{{Library: "Metal", VRAM: "107.4 GiB"}}, catalog.Room{Bytes: 115319871897}},
		{[]server.InferenceCompute{{Library: "CUDA", VRAM: "10.5 GiB"}, {Library: "ROCm", VRAM: "16.0 GiB"}}, catalog.Room{Bytes: 26<<30 + 512<<20}},
		{[]server.InferenceCompute{{Library: "cpu", VRAM: "32.0 GiB"}}, catalog.Room{Bytes: 24 << 30, CPU: true}},
		{nil, catalog.Room{}},
	} {
		if got := roomOf(tt.logged); got != tt.want {
			t.Errorf("%+v has room %+v, want %+v", tt.logged, got, tt.want)
		}
	}
}

func TestNewer(t *testing.T) {
	const pushTime = 1700000000
	older, after := time.Unix(pushTime-60, 0), time.Unix(pushTime+60, 0)

	tests := []struct {
		name   string
		local  []api.ListModelResponse
		status int // of the local server
		want   bool
	}{
		{
			name:  "matching digest",
			local: []api.ListModelResponse{{Model: "test-model:latest", Digest: "upstream", ModifiedAt: older}},
		},
		{
			name:  "newer upstream",
			local: []api.ListModelResponse{{Model: "test-model:latest", Digest: "local", ModifiedAt: older}},
			want:  true,
		},
		{
			// manifest lists are reported by their child's digest
			name:  "different digest pulled after push",
			local: []api.ListModelResponse{{Model: "test-model:latest", Digest: "local", ModifiedAt: after}},
		},
		{
			name:  "missing model",
			local: []api.ListModelResponse{{Model: "other-model:latest", Digest: "local", ModifiedAt: older}},
		},
		{
			name:   "server error",
			status: http.StatusInternalServerError,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The app does not see the server's models folder.
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("USERPROFILE", home) // os.UserHomeDir uses USERPROFILE on Windows.
			t.Setenv("OLLAMA_MODELS", "")

			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("ollama-content-digest", "upstream")
				w.Header().Set("ollama-push-time", fmt.Sprint(pushTime))
			}))
			defer registry.Close()
			was := OllamaDotCom
			OllamaDotCom = registry.URL
			defer func() { OllamaDotCom = was }()

			ollama := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tt.status != 0 {
					w.WriteHeader(tt.status)
				}
				json.NewEncoder(w).Encode(api.ListResponse{Models: tt.local})
			}))
			defer ollama.Close()
			t.Setenv("OLLAMA_HOST", ollama.URL)

			if got := newer(t.Context(), NewClient(), "test-model"); got != tt.want {
				t.Errorf("newer() = %v, want %v", got, tt.want)
			}
		})
	}
}
