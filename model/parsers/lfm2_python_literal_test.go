package parsers

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

// TestLFM2Parser_PythonLiteralStringEscapes covers Python string escapes inside
// list and dict arguments, which are decoded through pythonLiteralToJSON.
func TestLFM2Parser_PythonLiteralStringEscapes(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    map[string]any
	}{
		{
			name:    "escaped_apostrophe_in_list",
			content: `write_file(lines=['don\'t'])`,
			want: map[string]any{
				"lines": []any{"don't"},
			},
		},
		{
			name:    "escaped_apostrophe_and_newline_in_edit_dict",
			content: `edit_file(edits=[{'old':'don\'t\nstop','new':'do\nstop'}])`,
			want: map[string]any{
				"edits": []any{
					map[string]any{"old": "don't\nstop", "new": "do\nstop"},
				},
			},
		},
		{
			name:    "literal_backslashes_in_list",
			content: `write_file(lines=['C:\\new\\table', '\d+\s+\q'])`,
			want: map[string]any{
				"lines": []any{`C:\new\table`, `\d+\s+\q`},
			},
		},
		{
			name:    "nested_list_and_dict",
			content: `update(items=[['a', 'it\'s'], {'k': 'v', 'none': None}])`,
			want: map[string]any{
				"items": []any{
					[]any{"a", "it's"},
					map[string]any{"k": "v", "none": nil},
				},
			},
		},
		{
			name:    "json_literal_keeps_fast_path",
			content: `write_file(config={"enabled": true, "count": 2, "path": "C:\\new"})`,
			want: map[string]any{
				"config": map[string]any{"enabled": true, "count": float64(2), "path": `C:\new`},
			},
		},
	}

	parser := &LFM2Parser{}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			call, err := parser.parseToolCallContent(tt.content)
			if err != nil {
				t.Fatalf("parseToolCallContent() error = %v", err)
			}
			for key, want := range tt.want {
				got, ok := call.Function.Arguments.Get(key)
				if !ok {
					t.Fatalf("argument %q missing, got %v", key, call.Function.Arguments.ToMap())
				}
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("argument %q mismatch (-want +got):\n%s", key, diff)
				}
			}
		})
	}
}

// TestLFM2Parser_PythonLiteralStringEscapesSplit feeds each call through Add at
// every byte offset inside its body to check the streaming path.
func TestLFM2Parser_PythonLiteralStringEscapesSplit(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    map[string]any
	}{
		{
			name:    "escaped_apostrophe_in_list",
			content: `write_file(lines=['don\'t'])`,
			want: map[string]any{
				"lines": []any{"don't"},
			},
		},
		{
			name:    "escaped_apostrophe_and_newline_in_edit_dict",
			content: `edit_file(edits=[{'old':'don\'t\nstop','new':'do\nstop'}])`,
			want: map[string]any{
				"edits": []any{
					map[string]any{"old": "don't\nstop", "new": "do\nstop"},
				},
			},
		},
		{
			name:    "literal_backslashes_in_list",
			content: `write_file(lines=['C:\\new\\table', '\d+\s+\q'])`,
			want: map[string]any{
				"lines": []any{`C:\new\table`, `\d+\s+\q`},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const (
				startTag = "<|tool_call_start|>"
				endTag   = "<|tool_call_end|>"
			)
			body := "[" + tt.content + "]"
			// Split at every byte offset inside the call body, with the
			// opening tag in the first chunk and the closing tag in the second.
			for split := 0; split < len(body); split++ {
				parser := &LFM2Parser{}
				parser.Init(nil, nil, &api.ThinkValue{Value: false})

				if _, _, calls, err := parser.Add(startTag+body[:split], false); err != nil || len(calls) != 0 {
					t.Fatalf("split %d: premature calls %v (err %v)", split, calls, err)
				}
				_, _, calls, err := parser.Add(body[split:]+endTag, true)
				if err != nil {
					t.Fatalf("split %d: Add() error = %v", split, err)
				}
				if len(calls) != 1 {
					t.Fatalf("split %d: got %d calls, want 1", split, len(calls))
				}
				for key, want := range tt.want {
					got, ok := calls[0].Function.Arguments.Get(key)
					if !ok {
						t.Fatalf("split %d: argument %q missing, got %v", split, key, calls[0].Function.Arguments.ToMap())
					}
					if diff := cmp.Diff(want, got); diff != "" {
						t.Errorf("split %d: argument %q mismatch (-want +got):\n%s", split, key, diff)
					}
				}
			}
		})
	}
}
