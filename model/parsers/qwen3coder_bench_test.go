package parsers

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkQwen3CoderToolStream(b *testing.B) {
	var ts []api.Tool
	for i := 0; i < 10; i++ {
		var t api.Tool
		js := fmt.Sprintf(`{"type":"function","function":{"name":"tool_%d","description":"d","parameters":{"type":"object","required":["data"],"properties":{"data":{"type":"string","description":"x"}}}}}`, i)
		if err := json.Unmarshal([]byte(js), &t); err != nil {
			b.Fatal(err)
		}
		ts = append(ts, t)
	}
	for _, size := range []int{2 << 10, 80 << 10} {
		val := strings.Repeat("abcdefgh", size/8)
		s := "<tool_call>\n<function=tool_9>\n<parameter=data>\n" + val + "\n</parameter>\n</function>\n</tool_call>"
		var cs []string
		for i := 0; i < len(s); i += 4 {
			cs = append(cs, s[i:min(i+4, len(s))])
		}
		b.Run(fmt.Sprintf("args=%dKB", size>>10), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				p := Qwen3CoderParser{}
				p.Init(ts, nil, nil)
				var got int
				for i, c := range cs {
					_, _, calls, err := p.Add(c, i == len(cs)-1)
					if err != nil {
						b.Fatal(err)
					}
					got += len(calls)
				}
				if got != 1 {
					b.Fatalf("calls=%d", got)
				}
			}
		})
	}
}
