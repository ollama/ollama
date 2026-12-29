//go:build windows || darwin

package ui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestDirectory(t *testing.T) {
	public := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Cookie") != "" || r.Header.Get("Authorization") != "" {
			t.Error("desktop credentials were forwarded")
		}
		switch r.URL.Path {
		case "/search":
			q := r.URL.Query()
			if slices.Equal(q["c"], []string{"local", "audio"}) {
				fmt.Fprint(w, `<a href="/library/voice"><h2>voice</h2><span>audio</span></a>`)
				return
			}
			if q.Get("q") == "absent" {
				fmt.Fprint(w, "<p>No models found.</p>")
				return
			}
			if q.Get("q") == "broken" {
				fmt.Fprint(w, "<h1>Page unavailable</h1>")
				return
			}
			if q.Get("q") != "giant & tiny" || q.Get("page") != "2" || !slices.Equal(q["c"], []string{"local", "vision"}) || q.Get("s") != "8" || q.Get("o") != "newest" || r.Header.Get("HX-Request") != "true" {
				t.Errorf("wrong search %s", r.URL)
			}
			fmt.Fprint(w, `<li><a href="/library/gemma4"><h2><span>gemma4</span></h2>
                <span>vision</span><span>tools</span><span>cloud</span><span>speech</span>
                <p>Large &amp; small. <b>Try one.</b></p>
                <span title="220,000 downloads"><svg></svg><span>3.1M</span></span>
                <span title="Context window">256K</span><span>e2b</span><span>31b</span>
                </a></li><li><a href="/author/small"><h2>small</h2></a></li>
                <a href="https://other.invalid/bad"><h2>evil</h2></a><a href="/library/../fake"><h2>evil</h2></a>
                <a href="/not/aModel">unrelated</a>
                <li hx-get="/search?page=3&amp;q=test"></li>`)
		case "/library/gemma4/tags", "/author/small/tags":
			base := strings.TrimSuffix(r.URL.Path, "/tags")
			fmt.Fprintf(w, `<a href="%[1]s:e2b">small</a>
              <a href="%[1]s:e2b">small • 2GB - 3GB • 128K context window • Text, Image input • 1 year ago</a>
              <a href="%[1]s:e2b">small • 2GB</a>
              <a href="%[1]s:31b-cloud">cloud • Low Usage • 256K context window • Text input</a>
              <a href="/other/family:cloud">incorrect • 5GB</a>`, base)
		default:
			t.Errorf("unexpected public path %s", r.URL.Path)
		}
	}))
	defer public.Close()
	old := OllamaDotCom
	OllamaDotCom = public.URL
	defer func() { OllamaDotCom = old }()
	h := (&Server{Token: "test-key"}).Handler()
	get := func(path string, status int) string {
		t.Helper()
		w := httptest.NewRecorder()
		r := httptest.NewRequest("GET", "/api/v1/models/"+path, nil)
		r.AddCookie(&http.Cookie{Name: "token", Value: "test-key"})
		h.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("%s returned %d %s", path, w.Code, w.Body.String())
		}
		return w.Body.String()
	}
	var page catalogPage
	err := json.Unmarshal([]byte(get("catalog?q=giant+%26+tiny&page=2&c=local&c=vision&s=8&o=newest", 200)), &page)
	if err != nil || len(page.Models) != 2 || !page.More || page.Models[1].Name != "author/small" {
		t.Fatalf("bad results %+v, %v", page, err)
	}
	item := page.Models[0]
	if item.Name != "gemma4" || item.Context != "256K" || item.Downloads != "3.1M" || item.Description != "Large & small. Try one." || !slices.Equal(item.Features, []string{"vision", "tools", "cloud", "speech"}) || !slices.Equal(item.Sizes, []string{"e2b", "31b"}) {
		t.Fatalf("%+v", item)
	}
	for _, family := range []string{"gemma4", "author/small"} {
		var variants []catalogVariant
		err := json.Unmarshal([]byte(get("variants?model="+family, 200)), &variants)
		if err != nil || len(variants) != 2 || variants[0].Name != family+":e2b" || variants[0].Size != "2GB - 3GB" || variants[0].Context != "128K" || variants[0].Input != "Text, Image" || variants[0].Cloud || !variants[1].Cloud {
			t.Fatalf("bad variants %+v %v", variants, err)
		}
	}
	if !strings.Contains(get("catalog?c=local&c=audio", 200), `"features":["audio"]`) {
		t.Error("missing audio input filter")
	}
	if !strings.Contains(get("catalog?q=absent", 200), `"models":[]`) {
		t.Error("missing empty list")
	}
	get("catalog?q=broken", 502)
	for _, path := range []string{"catalog?page=-1", "catalog?c=other", "variants?model=gemma4:tag", "variants?model=../path", "variants?model=someone.invalid/foo/bar", "variants?model=https://invalid.example"} {
		get(path, 400)
	}
}

func TestInstalledModelActions(t *testing.T) {
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags", "/api/ps":
			fmt.Fprint(w, `{"models":[{"name":"small:latest","digest":"a1"},{"name":"proxy:latest","remote_host":"https://ollama.com","digest":"a2"}]}`)
		case "/api/delete":
			var req api.DeleteRequest
			if r.Method != "DELETE" || json.NewDecoder(r.Body).Decode(&req) != nil || req.Model != "small:latest" {
				t.Error("wrong deletion")
			}
			fmt.Fprint(w, `{}`)
		case "/api/generate":
			var req api.GenerateRequest
			if json.NewDecoder(r.Body).Decode(&req) != nil || req.Model != "small:latest" || req.KeepAlive == nil || req.KeepAlive.Duration != 0 || req.Prompt != "" {
				t.Error("wrong unload")
			}
			fmt.Fprint(w, `{"done":true,"done_reason":"unload"}`)
		case "/api/pull":
			var req api.PullRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
			}
			fmt.Fprintln(w, `{"status":"pulling layer","digest":"test","total":10,"completed":1}`)
			switch req.Model {
			case "incomplete":
				return
			case "failure":
				fmt.Fprintln(w, `{"error":"disk full"}`)
			case "small", "author/small:q4":
				fmt.Fprintln(w, `{"status":"success"}`)
			default:
				t.Errorf("unexpected pull %s", req.Model)
			}
		default:
			t.Errorf("unexpected engine path %s", r.URL.Path)
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	h := (&Server{Token: "access"}).Handler()
	action := func(path, body string, status int) string {
		t.Helper()
		method := "POST"
		if path == "installed" {
			method = "DELETE"
		}
		r := httptest.NewRequest(method, "/api/v1/models/"+path, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		if status != 403 || body != "" {
			r.AddCookie(&http.Cookie{Name: "token", Value: "access"})
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("%s %s got %d: %s", path, body, w.Code, w.Body)
		}
		return w.Body.String()
	}
	const current = `{"model":"small","digest":"a1"}`
	for _, path := range []string{"installed", "unload", "pull"} {
		action(path, "", 403)
		action(path, `{"model":"small","digest":"outdated"}`, 409)
		action(path, `{"model":"small"}`, 409)
		action(path, `{"model":"unknown","digest":"a1"}`, 409)
		action(path, `{"model":"small","digest":"a1","other":true}`, 400)
	}
	action("unload", current, 204)
	action("unload", `{"model":"proxy","digest":"a2"}`, 400)
	action("installed", current, 204)
	for _, body := range []string{current, `{"model":"author/small:q4"}`} {
		progress := action("pull", body, 200)
		if !strings.Contains(progress, `"completed":1`) || !strings.Contains(progress, `"status":"success"`) {
			t.Error(progress)
		}
	}
	for _, name := range []string{"incomplete", "failure"} {
		if !strings.Contains(action("pull", `{"model":"`+name+`"}`, 200), `"error":`) {
			t.Error("missing failure")
		}
	}
	for _, name := range []string{"gemma4:31b-cloud", "gemma4:cloud", "../path", "remote.test/ns/model:42", "http://host/name"} {
		action("pull", `{"model":"`+name+`"}`, 400)
	}
	t.Setenv("OLLAMA_HOST", "http://192.0.2.1:11434")
	action("installed", current, 403)
}

func TestModelPullStopsWhenRequestCloses(t *testing.T) {
	stopped := make(chan struct{})
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[]}`)
			return
		}
		fmt.Fprintln(w, `{"status":"pulling manifest"}`)
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
			close(stopped)
		case <-time.After(4 * time.Second):
			t.Error("pull was not cancelled")
		}
	}))
	defer engine.Close()
	t.Setenv("OLLAMA_HOST", engine.URL)
	desktop := httptest.NewServer((&Server{Dev: true}).Handler())
	defer desktop.Close()
	res, err := desktop.Client().Post(desktop.URL+"/api/v1/models/pull", "application/json", strings.NewReader(`{"model":"tiny"}`))
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("engine still connected")
	}
}
