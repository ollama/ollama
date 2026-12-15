package tools

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func benchTools(b *testing.B) []api.Tool {
	var ts []api.Tool
	for i := 0; i < 10; i++ {
		var t api.Tool
		js := fmt.Sprintf(`{"type":"function","function":{"name":"tool_%d","description":"d","parameters":{"type":"object","required":["data"],"properties":{"data":{"type":"string","description":"x"},"n":{"type":"integer"}}}}}`, i)
		if err := json.Unmarshal([]byte(js), &t); err != nil {
			b.Fatal(err)
		}
		ts = append(ts, t)
	}
	return ts
}

func benchChunks(s string, n int) []string {
	var out []string
	for i := 0; i < len(s); i += n {
		out = append(out, s[i:min(i+n, len(s))])
	}
	return out
}

func BenchmarkToolsParserStream(b *testing.B) {
	ts := benchTools(b)
	for _, size := range []int{2 << 10, 80 << 10} {
		for _, tag := range []string{"<tool_call>", "{"} {
			val := strings.Repeat("abcdefgh", size/8)
			var s string
			if tag == "{" {
				s = `{"name":"tool_9","arguments":{"data":"` + val + `","n":3}}`
			} else {
				s = `<tool_call>{"name":"tool_9","arguments":{"data":"` + val + `","n":3}}</tool_call>`
			}
			cs := benchChunks(s, 4)
			b.Run(fmt.Sprintf("tag=%s/args=%dKB", tag, size>>10), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					p := NewParserWithTag(ts, tag)
					var got int
					for _, c := range cs {
						calls, _ := p.Add(c)
						got += len(calls)
					}
					if got != 1 {
						b.Fatalf("calls=%d", got)
					}
				}
			})
		}
	}
}
