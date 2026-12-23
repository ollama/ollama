package llm

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

func TestLlamaCompletionMatchedStop(t *testing.T) {
	for _, tc := range []struct {
		kind, word string
		want       *string
	}{
		{"word", "END", new("END")}, {"word", "", nil}, {"eos", "", new("")}, {"limit", "", new("")},
	} {
		t.Run(tc.kind+tc.word, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				fmt.Fprintf(w, "data: {\"stop\":true,\"stop_type\":%q,\"stopping_word\":%q,\"content\":\"last\"}\n\n", tc.kind, tc.word)
			}))
			defer srv.Close()
			n := srv.Listener.Addr().(*net.TCPAddr).Port
			runner := &llamaServerRunner{port: n, cmd: fakeRunningCmd(), sem: semaphore.NewWeighted(1), options: api.Options{Runner: api.Runner{NumCtx: 2048}}}
			opts := api.DefaultOptions()
			opts.Stop = []string{"END"}
			var got CompletionResponse
			err := runner.Completion(t.Context(), CompletionRequest{Prompt: "x", Options: &opts}, func(r CompletionResponse) { got = r })
			if err != nil {
				t.Fatal(err)
			}
			b, _ := json.Marshal(got)
			var evidence struct {
				Matched *string `json:"matched_stop"`
			}
			if err := json.Unmarshal(b, &evidence); err != nil {
				t.Fatal(err)
			}
			if !got.Done || got.Content != "last" || (tc.want == nil) != (evidence.Matched == nil) || tc.want != nil && *tc.want != *evidence.Matched {
				t.Fatal(string(b))
			}
		})
	}
}
