package renderers

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestToolCallFramesSortNestedSchemas(t *testing.T) {
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"update","parameters":{
		"type":"object","properties":{"config":{"type":"object","properties":{
			"zone":{"type":"string"},"count":{"type":"integer","minimum":9007199254740993}
		}}},"required":["config"]
	}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		layout, firstProperty string
	}{
		{"gemma4", "count"},
		{"qwen3.5", "zone"},
	} {
		t.Run(tt.layout, func(t *testing.T) {
			frames := ToolCallFramesForRenderer(tt.layout, tools)
			if frames == nil || len(frames.Calls) != 1 {
				t.Fatalf("missing frames for %s", tt.layout)
			}
			schema := string(frames.Calls[0].Schema)
			if !strings.Contains(schema, `"properties":{"`+tt.firstProperty+`":`) {
				t.Errorf("nested properties do not start with %q: %s", tt.firstProperty, schema)
			}
			if !strings.Contains(schema, `"minimum":9007199254740993`) {
				t.Errorf("large minimum changed: %s", schema)
			}
			alternate := string(frames.Calls[0].AlternateSchema)
			if tt.layout == "gemma4" {
				if !strings.Contains(alternate, `"properties":{"zone":`) || !strings.Contains(alternate, `"minimum":9007199254740993`) {
					t.Errorf("Gemma alternate lost the declared nested order or minimum: %s", alternate)
				}
			} else if alternate != "" {
				t.Errorf("unexpected alternate schema: %s", alternate)
			}
		})
	}
}

func TestGemmaToolCallSchemaKeepsReferencesAtTheirOriginalLocation(t *testing.T) {
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"update","parameters":{
		"type":"object","properties":{"config":{"type":"object","properties":{
			"zone":{"type":"string"},"count":{"$ref":"#/$defs/count"}
		}}},"$defs":{"count":{"type":"integer"}}
	}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	frames := ToolCallFramesForRenderer("gemma4", tools)
	if frames == nil || len(frames.Calls) != 1 {
		t.Fatalf("missing frames: %+v", frames)
	}
	if len(frames.Calls[0].AlternateSchema) != 0 {
		t.Errorf("reference-bearing schema has an alternate: %s", frames.Calls[0].AlternateSchema)
	}
	if got := string(frames.Calls[0].Schema); !strings.Contains(got, `"$ref":"#/$defs/count"`) {
		t.Errorf("missing reference in %s", got)
	}
}

func TestGemmaToolCallRootOrderBudget(t *testing.T) {
	var params api.ToolFunctionParameters
	if err := json.Unmarshal([]byte(`{
		"type":"object","additionalProperties":false,
		"properties":{"first":{"type":"string"},"second":{"type":"string"},
			"third":{"type":"string"},"fourth":{"type":"string"}}
	}`), &params); err != nil {
		t.Fatal(err)
	}
	property, _ := params.Properties.Get("first")
	property.Description = strings.Repeat("a", 2048)
	params.Properties.Set("first", property)
	tools := make(api.Tools, 24)
	for i := range tools {
		tools[i].Function = api.ToolFunction{Name: fmt.Sprintf("tool_%d", i), Parameters: params}
	}
	frames := ToolCallFramesForRenderer("gemma4", tools)
	if frames == nil || len(frames.Calls) != len(tools) {
		t.Fatal("missing call frames")
	}
	count, size := 0, 0
	for _, call := range frames.Calls {
		if len(call.AlternateSchema) > 0 {
			count++
			size += len(call.AlternateSchema)
		}
	}
	if count == 0 || count == len(tools) {
		t.Errorf("root order alternatives generated for %d of %d tools", count, len(tools))
	}
	if size > gemmaRootOrderBudget {
		t.Errorf("root order alternatives use %d bytes, budget %d", size, gemmaRootOrderBudget)
	}
}
