package mlxrunner

import (
	"errors"
	"net/http"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/gbnf"
)

func TestToolGrammarFallback(t *testing.T) {
	var unavailable *grammarEngine
	if job, err := unavailable.prepare(nil, `root ::= "text"`); job != nil || err != nil {
		t.Fatalf("optional tool grammar should fall back, got %v, %v", job, err)
	}
	var status api.StatusError
	if _, err := unavailable.prepare([]byte(schemaTag(`{"type":"object"}`)), `root ::= "text"`); !errors.As(err, &status) || status.StatusCode != http.StatusNotImplemented {
		t.Fatalf("explicit format should report runner unavailable, got %v", err)
	}

	pair := newToolConformancePair(t, "gemma4-small", "gemma4", toolExampleTools(t))
	engine := &grammarEngine{compiler: toolTestCompiler(t, newToolVocabulary(pair, ""))}
	job, err := engine.prepare(nil, "root ::= missing-rule")
	if err != nil {
		t.Fatal(err)
	}
	defer job.close()
	if grammar, err := job.resolve(t.Context()); grammar != nil || err != nil {
		t.Fatalf("bad tool grammar should fall back, got %v, %v", grammar, err)
	}
}

func TestGemmaToolDraftMasks(t *testing.T) {
	pair := newToolConformancePair(t, "gemma4-small", "gemma4", toolExampleTools(t))
	call := gbnf.GemmaToolOpen + "arbitrary{x-y:1,z:[]}" + gbnf.GemmaToolClose
	vocab := newToolVocabulary(pair, "plain "+call+" after")
	tok := loadTestTokenizer(t, vocab.ids, []int32{vocab.eos})
	compiler := toolTestCompiler(t, vocab)
	engine := &grammarEngine{tokenizer: tok, words: (len(vocab.pieces) + 31) / 32}
	for _, tc := range []struct {
		name, prefix, proposal string
		thinking               bool
	}{
		{"ordinary with EOS", "", "plain text", false},
		{"partial thought marker", "<|chan", "nel>thought<channel|>after", false},
		{"initial thinking", "", "reasoning<channel|>then " + call + " after", true},
		{"partial closing marker", "<chan", "nel|>after", true},
		{"split tool opener", "<|tool_", "call>call:arbitrary{}<tool_call|>then", false},
		{"near markers in text", "", "<|tool_caller> <channel_name> " + call, false},
		{"near markers in string", "", gbnf.GemmaToolOpen + `arbitrary{x:<|"|><tool_caller> <|"|anything<|"|>}` + gbnf.GemmaToolClose, false},
		{"successive calls", "before ", call + call + " after", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := pair.grammar(t, tc.thinking)
			want := &grammar{m: compileToolTestMatcher(t, compiler, source)}
			got := &grammar{m: compileToolTestMatcher(t, compiler, source)}
			for _, id := range vocab.tokenize(tc.prefix) {
				if errs := engine.accept([]*grammar{want, got}, []int32{id, id}); len(errs) != 0 {
					t.Fatal(errs)
				}
			}
			ids := append(vocab.tokenize(tc.proposal), vocab.eos)
			actual := make([]int32, (len(ids)+1)*engine.words)
			if _, err := engine.fill(got, actual, ids); err != nil {
				t.Fatal(err)
			}
			expected := make([]int32, engine.words)
			for i, id := range ids {
				if _, err := want.m.Fill(expected); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(expected, actual[i*engine.words:(i+1)*engine.words]) {
					t.Fatalf("draft mask differs before token %d", i)
				}
				if err := want.m.Accept(id); err != nil {
					t.Fatalf("grammar rejected draft token %d: %v", i, err)
				}
			}
			if _, err := got.m.Fill(expected); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(expected, actual[:engine.words]) {
				t.Fatal("draft masking did not roll back the matcher")
			}
		})
	}
}
