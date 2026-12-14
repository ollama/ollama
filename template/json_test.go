package template

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func TestUnescapeHTMLJSON(t *testing.T) {
	cases := []struct {
		name  string
		value any
		want  string
	}{
		{"no escapes", map[string]string{"a": "b"}, `{"a":"b"}`},
		{"html characters", "a < b && c > d", `"a < b && c > d"`},
		{"line and paragraph separators", "a\u2028b\u2029c", "\"a\u2028b\u2029c\""},
		{"other escapes are kept", "quote \" tab \t nul \x00", `"quote \" tab \t nul \u0000"`},
		{"escaped backslash before an html escape", `\u003c`, `"\\u003c"`},
		{"escaped backslash before html character", `\<`, `"\\<"`},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got, err := marshalJSON(tt.value)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tt.want, string(got)); diff != "" {
				t.Errorf("mismatch (-want +got):\n%s", diff)
			}

			// The output must still decode to the original value.
			want, err := json.Marshal(tt.value)
			if err != nil {
				t.Fatal(err)
			}
			var gotValue, wantValue any
			if err := json.Unmarshal(got, &gotValue); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(want, &wantValue); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(wantValue, gotValue); diff != "" {
				t.Errorf("decoded value changed (-want +got):\n%s", diff)
			}
		})
	}
}

func TestExecuteToolsWithoutHTMLEscaping(t *testing.T) {
	tmpl, err := Parse(`{{- if .Tools }}{{ range .Tools }}{{ . }}
{{ end }}{{ json .Tools }}
{{ end }}
{{- range .Messages }}{{ range .ToolCalls }}{{ .Function.Arguments }}
{{ json .Function.Arguments }}
{{ end }}{{ end }}`)
	if err != nil {
		t.Fatal(err)
	}

	props := api.NewToolPropertiesMap()
	props.Set("cmd", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "a shell command, e.g. a && b > c"})
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "shell",
			Description: "Run <cmd> & return its output",
			Parameters:  api.ToolFunctionParameters{Type: "object", Properties: props},
		},
	}}

	args := api.NewToolCallFunctionArguments()
	args.Set("cmd", "cd src && make > out.log")

	var b bytes.Buffer
	if err := tmpl.Execute(&b, Values{
		Tools: tools,
		Messages: []api.Message{
			{Role: "user", Content: "build it"},
			{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "shell", Arguments: args}}}},
		},
	}); err != nil {
		t.Fatal(err)
	}

	tool := `{"type":"function","function":{"name":"shell","description":"Run <cmd> & return its output","parameters":{"type":"object","properties":{"cmd":{"type":"string","description":"a shell command, e.g. a && b > c"}}}}}`
	want := tool + "\n[" + tool + "]\n" +
		`{"cmd":"cd src && make > out.log"}` + "\n" +
		`{"cmd":"cd src && make > out.log"}` + "\n"
	if diff := cmp.Diff(want, b.String()); diff != "" {
		t.Errorf("mismatch (-want +got):\n%s", diff)
	}
}
