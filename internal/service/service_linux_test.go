//go:build linux

package service

import (
	"reflect"
	"testing"
)

func TestParseEnvironment(t *testing.T) {
	tests := []struct {
		name string
		env  string
		want map[string]string
	}{
		{
			name: "unquoted",
			env:  `PATH=/usr/bin:/bin OLLAMA_MODELS=/media/user/models OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_HOST="0.0.0.0:11434" OLLAMA_ORIGINS=* OLLAMA_NO_CLOUD=0`,
			want: map[string]string{
				"PATH":                  "/usr/bin:/bin",
				"OLLAMA_MODELS":         "/media/user/models",
				"OLLAMA_CONTEXT_LENGTH": "8192",
				"OLLAMA_HOST":           "0.0.0.0:11434",
				"OLLAMA_ORIGINS":        "*",
				"OLLAMA_NO_CLOUD":       "0",
			},
		},
		{
			name: "quoted assignment with spaces",
			env:  `"OLLAMA_MODELS=/mnt/My Models" OLLAMA_ORIGINS=*`,
			want: map[string]string{
				"OLLAMA_MODELS":  "/mnt/My Models",
				"OLLAMA_ORIGINS": "*",
			},
		},
		{
			name: "quoted value with spaces",
			env:  `OLLAMA_MODELS="/mnt/My Models" OLLAMA_NO_CLOUD=1`,
			want: map[string]string{
				"OLLAMA_MODELS":   "/mnt/My Models",
				"OLLAMA_NO_CLOUD": "1",
			},
		},
		{
			name: "escaped quote",
			env:  `GREETING="hello \"world\""`,
			want: map[string]string{"GREETING": `hello "world"`},
		},
		{
			name: "systemd escapes",
			env:  "MODELS=\"/mnt/a\\$b/\\`c\\`\"",
			want: map[string]string{"MODELS": "/mnt/a$b/`c`"},
		},
		{
			name: "empty and malformed",
			env:  ` = value broken OLLAMA_MODELS=/models`,
			want: map[string]string{"OLLAMA_MODELS": "/models"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := parseEnvironment(tt.env); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("parseEnvironment(%q) = %#v, want %#v", tt.env, got, tt.want)
			}
		})
	}
}

func TestSplitEnvironment(t *testing.T) {
	got := splitEnvironment(`A=1 "B=two words" C="three words"`)
	want := []string{"A=1", "B=two words", "C=three words"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("splitEnvironment() = %#v, want %#v", got, want)
	}
}

func TestParseEnvironmentFiles(t *testing.T) {
	value := "/etc/ollama.env (ignore_errors=no) /usr/lib/ollama/env (ignore_errors=yes)"
	got := parseEnvironmentFiles(value)
	want := []environmentFile{
		{path: "/etc/ollama.env", ignore: false},
		{path: "/usr/lib/ollama/env", ignore: true},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("parseEnvironmentFiles() = %#v, want %#v", got, want)
	}
}

func TestParseEnvironmentFile(t *testing.T) {
	data := []byte("A=1\n# comment\nB=\"two words\"\nC=line\\\ncontinued\n")
	got := parseEnvironmentFile(data)
	want := map[string]string{"A": "1", "B": "two words", "C": "linecontinued"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("parseEnvironmentFile() = %#v, want %#v", got, want)
	}
}

func TestParseEnvironmentFilesWithSpaces(t *testing.T) {
	value := "/etc/ollama config/service.env (ignore_errors=no)"
	got := parseEnvironmentFiles(value)
	want := []environmentFile{{path: "/etc/ollama config/service.env", ignore: false}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("parseEnvironmentFiles() = %#v, want %#v", got, want)
	}
}
