package mlxrunner

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
)

func assertJSONSchemaWhitespaceBounded(t *testing.T, value any) {
	t.Helper()
	switch v := value.(type) {
	case map[string]any:
		if v["type"] == "json_schema" {
			n, ok := v["max_whitespace_cnt"].(float64)
			if !ok || n <= 0 || n > 80 {
				t.Fatalf("json_schema max_whitespace_cnt = %v, want a positive bound no larger than 80", v["max_whitespace_cnt"])
			}
		}
		for _, child := range v {
			assertJSONSchemaWhitespaceBounded(t, child)
		}
	case []any:
		for _, child := range v {
			assertJSONSchemaWhitespaceBounded(t, child)
		}
	}
}

func TestRequestGrammarBoundsJSONSchemaWhitespace(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","properties":{"answer":{"type":"string"}}}`)
	for _, req := range []llm.CompletionRequest{
		{Format: schema},
		{Format: json.RawMessage(`"json"`)},
		{Format: schema, ThinkingClose: []string{"</think>"}},
	} {
		var tag any
		if err := json.Unmarshal(requestGrammar(req), &tag); err != nil {
			t.Fatal(err)
		}
		assertJSONSchemaWhitespaceBounded(t, tag)
	}
}

func requestGrammarTestCompiler(t *testing.T, pieces []string, eos int32) *xgrammar.Compiler {
	t.Helper()
	dir := os.Getenv("OLLAMA_XGRAMMAR_LIBRARY_DIR")
	if dir == "" {
		path, err := mlx.LoadedLibraryPath()
		if err != nil {
			t.Skipf("native MLX payload is not built: %v", err)
		}
		dir = filepath.Dir(path)
	}
	compiler, err := xgrammar.New(dir, pieces, len(pieces), []int32{eos}, 8, 128<<20)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			t.Skipf("native xgrammar payload is not built: %v", err)
		}
		t.Fatal(err)
	}
	t.Cleanup(compiler.Close)
	return compiler
}

func TestRequestGrammarRejectsExcessiveWhitespace(t *testing.T) {
	const (
		open int32 = iota
		close
		newline
		eos
	)
	pieces := []string{"{", "}", "\n", "<eos>"}
	compiler := requestGrammarTestCompiler(t, pieces, eos)
	format := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`{"type":"object"}`)})

	matcher, err := compiler.Compile(string(format))
	if err != nil {
		t.Fatal(err)
	}
	defer matcher.Close()
	if err := matcher.Accept(open); err != nil {
		t.Fatalf("grammar rejected the opening brace: %v", err)
	}
	for i := range 80 {
		if err := matcher.Accept(newline); err != nil {
			if i == 0 {
				t.Fatalf("grammar rejected the first newline: %v", err)
			}
			return
		}
	}
	t.Fatalf("grammar accepted 80 consecutive newlines inside the JSON object")
}

func TestRequestGrammarAcceptsBoundedWhitespace(t *testing.T) {
	const (
		open int32 = iota
		close
		newline
		eos
	)
	pieces := []string{"{", "}", "\n", "<eos>"}
	compiler := requestGrammarTestCompiler(t, pieces, eos)
	format := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`{"type":"object"}`)})

	matcher, err := compiler.Compile(string(format))
	if err != nil {
		t.Fatal(err)
	}
	defer matcher.Close()
	for _, token := range []int32{open, newline, newline, close, eos} {
		if err := matcher.Accept(token); err != nil {
			t.Fatalf("bounded whitespace rejected token %d: %v", token, err)
		}
	}
	if !matcher.Terminated() {
		t.Fatal("matcher not terminated after EOS")
	}
}
