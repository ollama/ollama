package renderers

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
)

func benchmarkTools(n int) []api.Tool {
	tools := make([]api.Tool, n)
	for i := range tools {
		tools[i] = api.Tool{
			Type: "function",
			Function: api.ToolFunction{
				Name:        fmt.Sprintf("tool_%d", i),
				Description: "Get current weather",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsMap(map[string]api.ToolProperty{
						"location": {
							Type:        api.PropertyType{"string"},
							Description: "City name",
						},
					}),
					Required: []string{"location"},
				},
			},
		}
	}
	return tools
}

// BenchmarkRenderManyTools guards against the tool list being built with
// repeated string concatenation, which makes allocations grow quadratically
// with the number of tools.
func BenchmarkRenderManyTools(b *testing.B) {
	messages := []api.Message{{Role: "user", Content: "What's the weather like?"}}
	think := &api.ThinkValue{Value: false}
	renderers := []struct {
		name     string
		renderer Renderer
	}{
		{"lfm2", &LFM2Renderer{}},
		{"cogito", &CogitoRenderer{}},
	}
	for _, r := range renderers {
		for _, n := range []int{100, 1000} {
			tools := benchmarkTools(n)
			b.Run(fmt.Sprintf("%s/tools=%d", r.name, n), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := r.renderer.Render(messages, tools, think); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
