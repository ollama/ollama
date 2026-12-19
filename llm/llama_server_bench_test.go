package llm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
)

func buildToolCallSSE(argBytes int, toolCall bool) string {
	var sb strings.Builder
	if toolCall {
		args := `{"data":"` + strings.Repeat("a", argBytes-12) + `"}`
		first := true
		for i := 0; i < len(args); i += 4 {
			part := args[i:min(i+4, len(args))]
			pj, _ := json.Marshal(part)
			if first {
				fmt.Fprintf(&sb, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"write_file\",\"arguments\":%s}}]}}]}\n\n", pj)
				first = false
			} else {
				fmt.Fprintf(&sb, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":%s}}]}}]}\n\n", pj)
			}
		}
		sb.WriteString("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n")
	} else {
		for i := 0; i < argBytes; i += 4 {
			sb.WriteString("data: {\"choices\":[{\"delta\":{\"content\":\"aaaa\"}}]}\n\n")
		}
		sb.WriteString("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
	}
	sb.WriteString("data: [DONE]\n\n")
	return sb.String()
}

func BenchmarkLlamaServerChatToolArgs(b *testing.B) {
	for _, size := range []int{8 << 10, 80 << 10} {
		for _, tc := range []bool{true, false} {
			body := buildToolCallSSE(size, tc)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/health":
					fmt.Fprint(w, `{"status":"ok"}`)
				case "/v1/chat/completions":
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprint(w, body)
				}
			}))
			var port int
			parts := strings.Split(srv.URL, ":")
			fmt.Sscanf(parts[len(parts)-1], "%d", &port)
			runner := &llamaServerRunner{
				port:    port,
				cmd:     fakeRunningCmd(),
				sem:     semaphore.NewWeighted(1),
				options: api.Options{Runner: api.Runner{NumCtx: 2048}},
			}
			name := fmt.Sprintf("toolcall=%v/%dKB(%d deltas)", tc, size>>10, size/4)
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				opts := api.DefaultOptions()
				for b.Loop() {
					err := runner.Chat(b.Context(), ChatRequest{
						Messages: []api.Message{{Role: "user", Content: "x"}},
						Options:  &opts,
					}, func(cr ChatResponse) {})
					if err != nil {
						b.Fatal(err)
					}
				}
			})
			srv.Close()
		}
	}
}
