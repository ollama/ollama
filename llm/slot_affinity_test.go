package llm

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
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
				if step.reply == "interrupted" {
					fmt.Fprintln(w, `data: {"id_slot":1,"content":"partial"}`)
					return
				}
				fmt.Fprintf(w, "data: {\"stop\":true,\"id_slot\":%s}\n\n", step.reply)
			}))
			defer srv.Close()
			runner := &llamaServerRunner{
				port:    srv.Listener.Addr().(*net.TCPAddr).Port,
				cmd:     fakeRunningCmd(),
				sem:     semaphore.NewWeighted(int64(tt.parallel)),
				launch:  llamaServerLaunchConfig{numParallel: tt.parallel},
				options: api.Options{Runner: api.Runner{NumCtx: 2048}},
			}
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
