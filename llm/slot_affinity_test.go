package llm

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
	"golang.org/x/sync/semaphore"
)

func TestCompletionSlotAffinity(t *testing.T) {
	type turn struct{ prompt, want, reply string }
	render := func(messages ...api.Message) string {
		t.Helper()
		prompt, err := renderers.RenderWithRenderer("qwen4", messages, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		return prompt
	}
	user := api.Message{Role: "user", Content: "hello"}
	first := render(user)
	next := render(user, api.Message{Role: "assistant", Thinking: "greet", Content: "hi"}, api.Message{Role: "user", Content: "again"})
	other := render(api.Message{Role: "user", Content: "goodbye"})
	for _, tt := range []struct {
		name     string
		parallel int
		steps    []turn
	}{
		{"follow-up on slot zero", 2, []turn{
			{first, "", "0"}, {next, "0", "0"}, {next + " more", "0", "1"},
		}},
		{"interleaved conversations", 2, []turn{
			{first, "", "1"}, {other, "", "0"}, {next, "1", "1"}, {other + " bye", "0", "0"},
		}},
		{"reused slot", 2, []turn{
			{first, "", "1"}, {other, "", "1"}, {next, "", "0"},
		}},
		{"missing or invalid slot", 2, []turn{
			{first, "", "null"}, {next, "", "2"}, {next + " more", "", "-1"}, {next + " more still", "", "0"},
		}},
		{"interrupted stream", 2, []turn{
			{first, "", "1"}, {other, "", "interrupted"}, {next, "", "0"},
		}},
		{"single slot", 1, []turn{
			{first, "", "0"}, {next, "", "0"},
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			steps := make(chan turn, 1)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				step := <-steps
				var req struct {
					Slot json.RawMessage `json:"id_slot"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
				}
				if string(req.Slot) != step.want {
					t.Errorf("prompt %q: id_slot = %q, want %q", step.prompt, req.Slot, step.want)
				}
				// llama-server only reports the assigned slot in the final chunk.
				fmt.Fprintln(w, `data: {"id_slot":-1,"content":"partial"}`)
				if step.reply == "interrupted" {
					return
				}
				fmt.Fprintf(w, "data: {\"stop\":true,\"id_slot\":%s}\n\n", step.reply)
			}))
			defer srv.Close()
			runner := newSlotTestRunner(srv, tt.parallel)
			for _, step := range tt.steps {
				steps <- step
				err := runner.Completion(t.Context(), CompletionRequest{Prompt: step.prompt}, func(CompletionResponse) {})
				if (err != nil) != (step.reply == "interrupted") {
					t.Fatalf("completion with reply %q: %v", step.reply, err)
				}
			}
		})
	}
}

func TestSlotAffinityConcurrentBranches(t *testing.T) {
	var a slotAffinity
	a.remember(a.observe(1, 2), "shared")
	const prompt = "shared conversation"
	a.remember(a.observe(0, 2), prompt)
	if got := a.take(prompt + " continues"); got == nil || *got != 0 {
		t.Fatal("did not select longest prefix")
	}
	// Only one of the two branches can claim the remaining slot.
	results := make(chan *int, 2)
	for range 2 {
		go func() { results <- a.take("shared branch") }()
	}
	claims := 0
	for range 2 {
		if id := <-results; id != nil {
			if *id != 1 {
				t.Fatalf("unexpected slot %d", *id)
			}
			claims++
		}
	}
	if claims != 1 {
		t.Fatalf("got %d claims, want 1", claims)
	}
}

func TestSlotAffinityLateCompletion(t *testing.T) {
	var a slotAffinity
	old := a.observe(0, 2)
	current := a.observe(0, 2)
	a.remember(current, "new")
	a.remember(old, "old")
	if a.take("old follow-up") != nil {
		t.Fatal("late completion replaced current slot")
	}
	if a.take("new") != nil {
		t.Fatal("identical prompt claimed a follow-up slot")
	}
	if a.take("new follow-up") == nil {
		t.Fatal("missing current slot")
	}
}

func newSlotTestRunner(srv *httptest.Server, parallel int) *llamaServerRunner {
	return &llamaServerRunner{
		port:    srv.Listener.Addr().(*net.TCPAddr).Port,
		cmd:     fakeRunningCmd(),
		sem:     semaphore.NewWeighted(int64(parallel)),
		launch:  llamaServerLaunchConfig{numParallel: parallel},
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
	}
}

func TestCompletionSlotAffinityUnpinnedInFlight(t *testing.T) {
	const (
		aFirst = "chat A: hello"
		aNext  = aFirst + "\nassistant: hi\nuser: follow up"
		aMore  = aNext + "\nassistant: ok\nuser: more"
		bFirst = "chat B: unrelated"
		bNext  = bFirst + "\nassistant: hi\nuser: follow up"
	)
	startedB := make(chan struct{})
	releaseB := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseB) }) }

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		var req struct {
			Prompt string          `json:"prompt"`
			Slot   json.RawMessage `json:"id_slot"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		partial := func() {
			fmt.Fprint(w, "data: {\"content\":\"partial\",\"id_slot\":-1}\n\n")
			w.(http.Flusher).Flush()
		}
		final := func(slot string) {
			fmt.Fprintf(w, "data: {\"stop\":true,\"id_slot\":%s}\n\n", slot)
		}
		switch req.Prompt {
		case aFirst:
			if string(req.Slot) != "" {
				t.Errorf("first A: id_slot = %q, want none", req.Slot)
			}
			partial()
			final("0")
		case bFirst:
			if string(req.Slot) != "" {
				t.Errorf("unpinned B: id_slot = %q, want none", req.Slot)
			}
			partial()
			close(startedB)
			<-releaseB
			final("0")
		case aNext:
			if string(req.Slot) != "" {
				t.Errorf("A follow-up while B streams: id_slot = %q, want none", req.Slot)
			}
			partial()
			final("1")
		case aMore:
			if string(req.Slot) != "1" {
				t.Errorf("second A follow-up: id_slot = %q, want 1", req.Slot)
			}
			partial()
			final("1")
		case bNext:
			if string(req.Slot) != "0" {
				t.Errorf("B follow-up: id_slot = %q, want 0", req.Slot)
			}
			partial()
			final("0")
		default:
			t.Errorf("unexpected prompt %q", req.Prompt)
		}
	}))
	defer srv.Close()
	defer release()
	runner := newSlotTestRunner(srv, 2)
	complete := func(prompt string) error {
		return runner.Completion(t.Context(), CompletionRequest{Prompt: prompt}, func(CompletionResponse) {})
	}

	if err := complete(aFirst); err != nil {
		t.Fatal(err)
	}
	doneB := make(chan error, 1)
	go func() { doneB <- complete(bFirst) }()
	select {
	case <-startedB:
	case err := <-doneB:
		t.Fatalf("B ended before streaming: %v", err)
	}

	// B is still streaming on slot 0. A follow-up must not request busy slot 0.
	if err := complete(aNext); err != nil {
		t.Fatal(err)
	}
	release()
	if err := <-doneB; err != nil {
		t.Fatal(err)
	}

	if err := complete(aMore); err != nil {
		t.Fatal(err)
	}
	if err := complete(bNext); err != nil {
		t.Fatal(err)
	}
}

func TestCompletionSlotAffinityOverlappingUnpinned(t *testing.T) {
	const (
		first      = "conversation zero"
		second     = "conversation one"
		firstNext  = first + "\nassistant: hi\nuser: again"
		secondNext = second + "\nassistant: hi\nuser: again"
	)
	arrived := make(chan string, 2)
	releaseAll := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseAll) }) }

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		var req struct {
			Prompt string          `json:"prompt"`
			Slot   json.RawMessage `json:"id_slot"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		partial := func() {
			fmt.Fprint(w, "data: {\"content\":\"partial\",\"id_slot\":-1}\n\n")
			w.(http.Flusher).Flush()
		}
		final := func(slot string) {
			fmt.Fprintf(w, "data: {\"stop\":true,\"id_slot\":%s}\n\n", slot)
		}
		switch req.Prompt {
		case first, second:
			if string(req.Slot) != "" {
				t.Errorf("prompt %q: id_slot = %q, want none", req.Prompt, req.Slot)
			}
			partial()
			arrived <- req.Prompt
			<-releaseAll
			if req.Prompt == first {
				final("0")
			} else {
				final("1")
			}
		case firstNext:
			if string(req.Slot) != "0" {
				t.Errorf("first follow-up: id_slot = %q, want 0", req.Slot)
			}
			partial()
			final("0")
		case secondNext:
			if string(req.Slot) != "1" {
				t.Errorf("second follow-up: id_slot = %q, want 1", req.Slot)
			}
			partial()
			final("1")
		default:
			t.Errorf("unexpected prompt %q", req.Prompt)
		}
	}))
	defer srv.Close()
	defer release()
	runner := newSlotTestRunner(srv, 2)
	complete := func(prompt string) error {
		return runner.Completion(t.Context(), CompletionRequest{Prompt: prompt}, func(CompletionResponse) {})
	}

	errs := make(chan error, 2)
	go func() { errs <- complete(first) }()
	go func() { errs <- complete(second) }()
	for range 2 {
		select {
		case <-arrived:
		case err := <-errs:
			t.Fatalf("request ended before streaming: %v", err)
		}
	}
	release()
	for range 2 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}

	if err := complete(firstNext); err != nil {
		t.Fatal(err)
	}
	if err := complete(secondNext); err != nil {
		t.Fatal(err)
	}
}
