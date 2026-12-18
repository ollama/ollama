package mlxrunner

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	runnermodel "github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/types/model"
)

// Real tokenizer validation reads manifests and tokenizer files without loading weights.
func TestToolCallFramesRealTokenizer(t *testing.T) {
	models := strings.Fields(os.Getenv("OLLAMA_TOOLCALL_TOKENIZER_MODELS"))
	if len(models) == 0 {
		t.Skip("set OLLAMA_TOOLCALL_TOKENIZER_MODELS to installed MLX tags")
	}
	for _, name := range models {
		t.Run(name, func(t *testing.T) {
			cfg, tok, compiler := loadToolValidationModel(t, name)
			parser := cfg.Parser
			if parser == "" {
				parser = toolGrammarTemplates[cfg.Renderer].parser
			}
			pair := newToolConformancePair(t, cfg.Renderer, parser, toolExampleTools(t))
			mask := make([]int32, (tok.VocabSize()+31)/32)
			engine := &grammarEngine{compiler: compiler, tokenizer: tok, words: len(mask)}
			for _, tc := range toolCallExamples {
				t.Run(tc.name, func(t *testing.T) {
					wire := pair.render(t, decodeToolFixture[[]api.ToolCall](t, tc.calls))
					g := &grammar{m: compileToolTestMatcher(t, compiler, pair.grammar(t, false))}
					for _, id := range append(tok.Encode(wire, false), tok.EOS()) {
						masked, err := engine.fill(g, mask, nil)
						if err != nil || masked && !toolTokenAllowed(mask, id) {
							t.Fatalf("mask rejected token %d (%q): %v", id, tok.Decode([]int32{id}), err)
						}
						if errs := engine.accept([]*grammar{g}, []int32{id}); len(errs) != 0 {
							t.Fatal(errs)
						}
					}
					if !g.m.Terminated() {
						t.Fatal("sample did not terminate at EOS")
					}
				})
			}
		})
	}
}

func loadToolValidationModel(t *testing.T, name string) (model.ConfigV2, *tokenizer.Tokenizer, *xgrammar.Compiler) {
	t.Helper()
	m, err := manifest.ParseNamedManifestForRunner(model.ParseName(name), manifest.RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	file, err := m.Config.Open()
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	var cfg model.ConfigV2
	if err := json.NewDecoder(file).Decode(&cfg); err != nil {
		t.Fatal(err)
	}
	r := runnermodel.Root{Manifest: m}
	config, err := m.ReadConfig("config.json")
	if err != nil {
		t.Fatal(err)
	}
	tok, err := r.LoadTokenizer(config)
	if err != nil {
		t.Fatal(err)
	}
	pieces := make([]string, tok.VocabSize())
	for i := range pieces {
		pieces[i] = tok.Decode([]int32{int32(i)})
	}
	return cfg, tok, toolTestCompilerForVocab(t, pieces, tok.EOSTokens())
}
