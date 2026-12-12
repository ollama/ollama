package cmd

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
)

func TestTaskPickerInventory(t *testing.T) {
	var tags, recommendations atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/tags":
			n := tags.Add(1)
			fmt.Fprintf(w, `{"models":[{"name":"local%d:latest"},{"name":"remote:cloud"}]}`, n)
		case "/api/experimental/model-recommendations":
			recommendations.Add(1)
			fmt.Fprint(w, `{"recommendations":[{"model":"remote:cloud"},{"model":"extra:cloud"},{"model":"other:latest"}]}`)
		case "/api/create":
			fmt.Fprintln(w, `{"status":"success"}`)
		default:
			t.Errorf("unexpected request: %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := &taskSession{sessionCtx: t.Context(), client: api.NewClient(base, server.Client()), info: &api.ShowResponse{}, cloudEnabled: true}
	run := func(text string) chatui.Reply {
		t.Helper()
		r, err := s.execute(t.Context(), chatui.Input{Text: text}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	check := func(cmd string, want ...string) {
		t.Helper()
		r, ok := run(cmd).Action.(chatui.Picker)
		if !ok {
			t.Fatalf("%s did not open a picker", cmd)
		}
		if r.RefreshItems != nil {
			var err error
			r.Items, err = r.RefreshItems()
			if err != nil {
				t.Fatal(err)
			}
		}
		var got []string
		for _, item := range r.Items {
			got = append(got, item.Name)
		}
		if r.Command != cmd || !slices.Equal(got, want) {
			t.Fatalf("%s got %q, want %q", cmd, got, want)
		}
	}
	check("/model", "local1:local", "remote:cloud", "extra:cloud")
	check("/local", "local1:local")
	check("/cloud", "remote:cloud", "extra:cloud")
	check("/load", "local1:local", "remote:cloud")
	check("/reviewer model", "local1:local", "remote:cloud", "extra:cloud")
	if tags.Load() != 1 || recommendations.Load() != 1 {
		t.Fatalf("requests: tags %d, recommendations %d", tags.Load(), recommendations.Load())
	}
	if got := run("/list").Text; got != "local2:latest\nremote:cloud" {
		t.Fatalf("/list returned %q", got)
	}
	check("/local", "local2:local")
	s.conversation.load([]api.Message{{Role: "user", Content: "Remember this"}})
	run("/save snapshot")
	check("/load", "local3:local", "remote:cloud")
	s.cloudEnabled = false
	check("/model", "local3:local")
}

func TestTaskPickerRefresh(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/tags" {
			t.Errorf("unexpected request: %s", r.URL.Path)
		}
		switch requests.Add(1) {
		case 1:
			close(started)
			select {
			case <-release:
				http.Error(w, "unavailable", http.StatusServiceUnavailable)
			case <-r.Context().Done():
			}
		default:
			fmt.Fprint(w, `{"models":[{"name":"new:latest"}]}`)
		}
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	base, _ := url.Parse(server.URL)
	s := &taskSession{sessionCtx: ctx, client: api.NewClient(base, server.Client())}
	s.inventory.list = &api.ListResponse{Models: []api.ListModelResponse{{Name: "old:latest"}}}
	open := func() chatui.Picker {
		t.Helper()
		r, err := s.modelPicker("/model")
		if err != nil || r.RefreshItems == nil || len(r.Items) != 1 || r.Items[0].Name != "old:local" {
			t.Fatalf("expected previous inventory during refresh, got %+v, %v", r, err)
		}
		return r
	}
	first := open()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal("no refresh")
	}
	second := open()
	close(release)
	for _, r := range []chatui.Picker{first, second} {
		if got, err := r.RefreshItems(); err != nil || !slices.Equal(got, r.Items) {
			t.Fatalf("failed refresh discarded previous choices: %v, %v", got, err)
		}
	}
	if requests.Load() != 1 {
		t.Fatal("overlapping pickers did not share the refresh")
	}
	items, err := open().RefreshItems()
	if err != nil || len(items) != 1 || items[0].Name != "new:local" {
		t.Fatalf("retry returned %+v, %v", items, err)
	}
	r, err := s.modelPicker("/model")
	if err != nil || r.RefreshItems != nil || !slices.Equal(r.Items, items) {
		t.Fatalf("refresh was not reused: %+v, %v", r, err)
	}
}

func TestTaskPickerSessionCancellation(t *testing.T) {
	start := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(start)
		<-r.Context().Done()
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	base, _ := url.Parse(server.URL)
	s := taskSession{sessionCtx: ctx, client: api.NewClient(base, server.Client())}
	s.refreshModels(nil)
	select {
	case <-start:
	case <-ctx.Done():
		t.Fatal("no prefetch")
	}
	r, err := s.modelPicker("/model")
	if err != nil || r.RefreshItems == nil {
		t.Fatalf("pending picker: %+v, %v", r, err)
	}
	cancel()
	if _, err := r.RefreshItems(); !errors.Is(err, context.Canceled) {
		t.Fatalf("refresh error = %v", err)
	}
}
