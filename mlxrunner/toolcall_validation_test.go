package mlxrunner

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	runnermodel "github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/types/model"
)

// Real tokenizer validation reads only the installed model's manifest and
// tokenizer files. No weights or GPU are needed.
func TestToolCallFramesRealTokenizer(t *testing.T) {
	models := strings.Fields(os.Getenv("OLLAMA_TOOLCALL_TOKENIZER_MODELS"))
	if len(models) == 0 {
		t.Skip("set OLLAMA_TOOLCALL_TOKENIZER_MODELS to space-separated installed MLX model tags")
	}
	tools := toolExampleTools(t)
	for _, name := range models {
		t.Run(name, func(t *testing.T) {
			cfg, tok, compiler := loadToolValidationModel(t, name)
			frames := renderers.ToolCallFramesForRenderer(cfg.Renderer, tools)
			if frames == nil {
				t.Fatalf("no tool frames for renderer %q", cfg.Renderer)
			}
			pair := newToolConformancePair(cfg.Renderer, tools, frames)
			if cfg.Parser != "" {
				pair.parser = cfg.Parser
			}
			metadata := &toolGrammarRequest{Frames: frames, Layout: cfg.Renderer, Count: len(frames.Calls)}
			format, err := (&Client{}).prepareToolFormat(t.Context(), metadata)
			if err != nil || format == "" {
				t.Fatalf("cannot prepare tool format: %v", err)
			}
			mask := make([]int32, (tok.VocabSize()+31)/32)
			engine := &grammarEngine{compiler: compiler, tokenizer: tok, words: len(mask)}
			for _, tc := range toolCallExamples {
				t.Run(tc.name, func(t *testing.T) {
					calls := decodeToolExample(t, tc.calls)
					sample := renderToolExample(t, pair, calls)
					job := engine.compile(format, metadata)
					defer job.close()
					g, err := job.resolve(t.Context())
					if err != nil || g == nil || g.selected == nil {
						t.Fatalf("cannot start format matcher: %v", err)
					}
					var prefix strings.Builder
					selected := 0
					for _, id := range append(tok.Encode(sample, false), tok.EOS()) {
						if next := g.selected.setup; next != nil {
							if _, err := next.resolve(t.Context()); err != nil {
								t.Fatalf("selected tool grammar failed after %q: %v", prefix.String(), err)
							}
							if !g.selected.ready(engine, nil) || g.selected.matcher == nil {
								t.Fatalf("selected tool grammar did not activate after %q", prefix.String())
							}
							selected++
						}
						for i := range mask {
							mask[i] = -1
						}
						masked, err := engine.fill(g, mask, nil)
						if err != nil {
							t.Fatal(err)
						}
						if masked && !toolTokenAllowed(mask, id) {
							t.Fatalf("mask rejected token %d (%q) after %q", id, tok.Decode([]int32{id}), prefix.String())
						}
						if errs := engine.accept([]*grammar{g}, []int32{id}); len(errs) != 0 {
							t.Fatalf("token %d (%q) after %q: %v", id, tok.Decode([]int32{id}), prefix.String(), errs)
						}
						prefix.WriteString(tok.Decode([]int32{id}))
					}
					if !g.m.Terminated() {
						t.Fatal("sample did not terminate at EOS")
					}
					if selected != len(calls) {
						t.Fatalf("activated %d selected grammars for %d rendered calls", selected, len(calls))
					}
				})
			}
			t.Logf("%s, %d tokenizer pieces, xgrammar %s", cfg.Renderer, tok.VocabSize(), compiler.Version())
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

// A corpus directory contains filtered requests from independent test client
// sessions. Prompt, authorization, and other request data are unnecessary.
func TestToolCallSchemaCorpus(t *testing.T) {
	dir := os.Getenv("OLLAMA_TOOLCALL_SCHEMA_CORPUS")
	if dir == "" {
		t.Skip("set OLLAMA_TOOLCALL_SCHEMA_CORPUS to a directory with filtered agent tool definitions")
	}
	for _, item := range []struct {
		client string
		tools  func([]byte) (api.Tools, error)
	}{
		{"claude", func(data []byte) (api.Tools, error) {
			var req anthropic.MessagesRequest
			if err := json.Unmarshal(data, &req); err != nil {
				return nil, err
			}
			chat, err := anthropic.FromMessagesRequest(req)
			if err != nil {
				return nil, err
			}
			return chat.Tools, nil
		}},
		{"codex", func(data []byte) (api.Tools, error) {
			var req openai.ResponsesRequest
			if err := json.Unmarshal(data, &req); err != nil {
				return nil, err
			}
			chat, err := openai.FromResponsesRequest(req)
			if err != nil {
				return nil, err
			}
			return chat.Tools, nil
		}},
	} {
		t.Run(item.client, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join(dir, item.client+"-tool-fields.json"))
			if err != nil {
				t.Fatal(err)
			}
			tools, err := item.tools(data)
			if err != nil {
				t.Fatal(err)
			}
			if len(tools) == 0 {
				t.Fatal("corpus has no functions")
			}
			for _, layout := range toolGrammarLayouts {
				t.Run(layout, func(t *testing.T) {
					frames := renderers.ToolCallFramesForRenderer(layout, tools)
					if frames == nil {
						t.Fatalf("cannot frame %d tools", len(tools))
					}
					pair := newToolConformancePair(layout, tools, frames)
					engine := &grammarEngine{compiler: toolTestCompiler(t, newToolVocabulary(pair, ""))}
					tag := pair.grammar(false, "parameter")
					metadata := &toolGrammarRequest{Layout: layout, Count: len(tools)}
					text, err := (&Client{}).prepareToolGBNF(t.Context(), tag, metadata)
					if err != nil {
						t.Fatal(err)
					}
					matcher, err := engine.compileToolGrammar(text, metadata)
					if err != nil {
						t.Fatal(err)
					}
					if matcher == nil {
						t.Fatal("no parameter matcher for captured schema")
					}
					matcher.Close()
					styles := make([]string, 0, len(frames.Calls))
					for _, call := range frames.Calls {
						styles = append(styles, call.Style)
					}
					slices.Sort(styles)
					t.Logf("%d tools, parameter_bytes=%d, styles=%v", len(tools), len(tag), slices.Compact(styles))
				})
			}
		})
	}
}

type toolCallReplayRow struct {
	Model      string
	Tools      api.Tools
	Response   string
	Think      bool
	Valid      *bool  // verdict from the baseline task or schema verifier
	DoneReason string `json:"done_reason"`
}

func TestToolCallGrammarReplay(t *testing.T) {
	files := strings.Split(os.Getenv("OLLAMA_TOOLCALL_REPLAY_FILES"), string(os.PathListSeparator))
	if len(files) == 1 && files[0] == "" {
		t.Skip("set OLLAMA_TOOLCALL_REPLAY_FILES to a path list of JSONL baseline responses")
	}
	for _, path := range files {
		t.Run(filepath.Base(path), func(t *testing.T) {
			file, err := os.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			scanner := bufio.NewScanner(file)
			scanner.Buffer(make([]byte, 64<<10), 8<<20)
			var loaded string
			var cfg model.ConfigV2
			var tok *tokenizer.Tokenizer
			var compiler *xgrammar.Compiler
			type replayCounts struct {
				acceptedValid, acceptedInvalid, rejectedValid, rejectedInvalid int
			}
			levels := []string{"function", "parameter"}
			counts := make([]replayCounts, len(levels))
			truncated, completed := 0, 0
			for line := 1; scanner.Scan(); line++ {
				var row toolCallReplayRow
				if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
					t.Fatalf("line %d: %v", line, err)
				}
				if row.Model == "" || len(row.Tools) == 0 || row.Response == "" || row.Valid == nil {
					t.Fatalf("line %d needs model, tools, response and a baseline verdict", line)
				}
				if row.DoneReason == "length" {
					truncated++
					continue
				}
				if row.Model != loaded {
					cfg, tok, compiler = loadToolValidationModel(t, row.Model)
					loaded = row.Model
				}
				frames := renderers.ToolCallFramesForRenderer(cfg.Renderer, row.Tools)
				if frames == nil {
					t.Fatalf("line %d has no tool frames for %q", line, cfg.Renderer)
				}
				pair := newToolConformancePair(cfg.Renderer, row.Tools, frames)
				if cfg.Parser != "" {
					pair.parser = cfg.Parser
				}
				functionAccepted := false
				for i, level := range levels {
					match, err := compiler.Compile(string(pair.grammar(row.Think, level)))
					if err != nil {
						t.Fatalf("line %d %s grammar failed to compile: %v", line, level, err)
					}
					token, offset, err := replayToolTokens(match, tok, row.Response)
					match.Close()
					if level == "function" {
						functionAccepted = err == nil
					}
					switch {
					case err == nil && *row.Valid:
						counts[i].acceptedValid++
					case err == nil:
						counts[i].acceptedInvalid++
					case *row.Valid:
						counts[i].rejectedValid++
						t.Logf("line %d %s would change a working response at token %d (byte %d), function accepted=%t: %v",
							line, level, token, offset, functionAccepted, err)
					default:
						counts[i].rejectedInvalid++
						t.Logf("line %d %s rejected an invalid response at token %d (byte %d), function accepted=%t: %v",
							line, level, token, offset, functionAccepted, err)
					}
				}
				completed++
			}
			if err := scanner.Err(); err != nil {
				t.Fatal(err)
			}
			if completed == 0 {
				t.Fatal("no completed responses to replay")
			}
			for i, level := range levels {
				n := counts[i]
				t.Logf("%s accepted valid=%d invalid=%d; rejected valid=%d invalid=%d; truncated=%d",
					level, n.acceptedValid, n.acceptedInvalid, n.rejectedValid, n.rejectedInvalid, truncated)
			}
		})
	}
}

func replayToolTokens(m *xgrammar.Matcher, tok *tokenizer.Tokenizer, raw string) (int32, int, error) {
	offset := 0
	for _, id := range tok.Encode(raw, false) {
		if err := m.Accept(id); err != nil {
			return id, offset, err
		}
		offset += len(tok.Decode([]int32{id}))
	}
	id := tok.EOS()
	if err := m.Accept(id); err != nil {
		return id, offset, err
	}
	if !m.Terminated() {
		return id, offset, fmt.Errorf("matcher did not terminate at EOS")
	}
	return id, offset, nil
}
