package openai

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
)

func benchStream(b *testing.B, n int, thinking bool) {
	b.ReportAllocs()
	mk := func(content, think string) api.ChatResponse {
		return api.ChatResponse{Model: "m", Message: api.Message{Role: "assistant", Content: content, Thinking: think}}
	}
	for b.Loop() {
		c := NewResponsesStreamConverter("resp_1", "msg_1", "m", ResponsesRequest{Model: "m"})
		if thinking {
			for i := 0; i < n; i++ {
				c.Process(mk("", "abcd"))
			}
		}
		for i := 0; i < n; i++ {
			c.Process(mk("abcd", ""))
		}
		c.Process(api.ChatResponse{Model: "m", Done: true, DoneReason: "stop"})
	}
	chunks := n
	if thinking {
		chunks = 2 * n
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(chunks), "ns/chunk")
}

func BenchmarkRespStream(b *testing.B) {
	for _, n := range []int{2000, 30000} {
		b.Run(fmt.Sprintf("content/N=%d", n), func(b *testing.B) { benchStream(b, n, false) })
		b.Run(fmt.Sprintf("think+content/N=%d", n), func(b *testing.B) { benchStream(b, n, true) })
	}
}

// replica of only the string accumulation (no converter)
func BenchmarkRespAccumOnly(b *testing.B) {
	for _, n := range []int{2000, 30000} {
		b.Run(fmt.Sprintf("N=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var s string
				for i := 0; i < n; i++ {
					s += "abcd"
				}
				_ = s
			}
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(n), "ns/chunk")
		})
	}
}
