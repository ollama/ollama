package llm

import (
	"errors"
	"log/slog"
	"slices"

	"github.com/ollama/ollama/fs/gguf"
)

// specialTokens holds the texts llama-server matches as special tokens.
type specialTokens struct {
	texts   map[string]struct{}
	lengths []int // distinct text lengths
	first   [256]bool
}

// specialTokenIDKeys name tokens llama.cpp may mark as control at load even
// when the GGUF types them as normal.
var specialTokenIDKeys = []string{
	"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
	"tokenizer.ggml.eom_token_id", "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.seperator_token_id",
	"tokenizer.ggml.padding_token_id", "tokenizer.ggml.mask_token_id", "tokenizer.ggml.cls_token_id",
	"tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.fim_suf_token_id", "tokenizer.ggml.fim_mid_token_id",
	"tokenizer.ggml.fim_pad_token_id", "tokenizer.ggml.fim_rep_token_id", "tokenizer.ggml.fim_sep_token_id",
}

// readSpecialTokens reads the tokens llama.cpp parses as special from a
// GGUF: those typed unknown, control or user-defined, and those named by the
// special token IDs.
func readSpecialTokens(path string) (*specialTokens, error) {
	m, err := gguf.ReadFileMetadata(path, -1)
	if err != nil {
		return nil, err
	}
	tokens := m.KeyValue("tokenizer.ggml.tokens").Strings()
	types := m.KeyValue("tokenizer.ggml.token_type").Ints()
	if len(tokens) == 0 || len(types) != len(tokens) {
		return nil, errors.New("no token types")
	}
	var texts []string
	for id, typ := range types {
		switch typ {
		case 2, 3, 4: // unknown, control, user-defined
			texts = append(texts, tokens[id])
		}
	}
	for _, key := range specialTokenIDKeys {
		if kv := m.KeyValue(key); kv.Valid() {
			if id := kv.Value.Uint(); id < uint64(len(tokens)) {
				texts = append(texts, tokens[id])
			}
		}
	}
	return newSpecialTokens(texts), nil
}

func newSpecialTokens(texts []string) *specialTokens {
	t := &specialTokens{texts: make(map[string]struct{}, len(texts))}
	for _, text := range texts {
		if text == "" {
			continue
		}
		t.texts[text] = struct{}{}
		t.first[text[0]] = true
		if !slices.Contains(t.lengths, len(text)) {
			t.lengths = append(t.lengths, len(text))
		}
	}
	return t
}

// overlapsContent reports whether a special token's text in the joined
// segments overlaps message content, so tokenizing the prompt whole could
// turn message text into a special token.
func (t *specialTokens) overlapsContent(segments []PromptSegment) bool {
	var prompt []byte
	var content []bool
	for _, seg := range segments {
		prompt = append(prompt, seg.Text...)
		for range len(seg.Text) {
			content = append(content, seg.Content)
		}
	}
	for i := range prompt {
		if !t.first[prompt[i]] {
			continue
		}
		for _, n := range t.lengths {
			if i+n > len(prompt) {
				continue
			}
			if _, ok := t.texts[string(prompt[i:i+n])]; ok && slices.Contains(content[i:i+n], true) {
				return true
			}
		}
	}
	return false
}

// specials returns the model's special tokens, or nil if they can't be read.
func (s *llamaServerRunner) specials() *specialTokens {
	s.specialOnce.Do(func() {
		if s.special != nil || s.launch.modelPath == "" {
			return
		}
		special, err := readSpecialTokens(s.launch.modelPath)
		if err != nil {
			slog.Debug("could not read special tokens; tokenizing message content separately", "error", err)
			return
		}
		s.special = special
	})
	return s.special
}
