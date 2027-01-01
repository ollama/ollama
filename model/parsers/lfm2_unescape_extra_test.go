package parsers

import (
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestLFM2Parser_PythonStringEscapesExtra(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    map[string]any
	}{
		{
			name:    "hex_escapes",
			content: `print(text="\x48\x65\x6c\x6c\x6f \xe9")`,
			want: map[string]any{
				"text": "Hello \u00e9",
			},
		},
		{
			name:    "octal_escapes",
			content: `print(text='\101\102\103 \0\7')`,
			want: map[string]any{
				"text": "ABC \x00\a",
			},
		},
		{
			name:    "invalid_hex_escape_stays_literal",
			content: `search(pattern='\x+ \x4')`,
			want: map[string]any{
				"pattern": `\x+ \x4`,
			},
		},
		{
			name:    "escaped_newline_continuation",
			content: "write_file(content='line1\\\nline2')",
			want: map[string]any{
				"content": "line1line2",
			},
		},
		{
			name:    "escaped_crlf_continuation",
			content: "write_file(content='line1\\\r\nline2')",
			want: map[string]any{
				"content": "line1line2",
			},
		},
		{
			name:    "windows_path_backslashes_preserved",
			content: `read_file(path='C:\\Users\\mohan\\new\\table.txt')`,
			want: map[string]any{
				"path": `C:\Users\mohan\new\table.txt`,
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
