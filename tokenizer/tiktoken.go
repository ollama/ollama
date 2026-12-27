package tokenizer

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strconv"
	"sync"
)

// LoadTiktoken loads a byte-pair vocabulary whose token ranks also order the
// merges. The caller supplies the checkpoint family's pretokenizer and the
// number of special slots after the mergeable vocabulary. The tokenizer
// config supplies the checkpoint's special token IDs.
func LoadTiktoken(data []byte, pattern string, reserved int, config *TokenizerConfig) (*Tokenizer, error) {
	if config == nil || len(config.TokenizerConfigJSON) == 0 {
		return nil, fmt.Errorf("tiktoken requires tokenizer_config.json")
	}
	split, err := compileSplit(pattern, "Isolated", false)
	if err != nil {
		return nil, err
	}
	lines := bytes.Split(bytes.TrimSpace(data), []byte{'\n'})
	if reserved < 0 || reserved > math.MaxInt32-len(lines) {
		return nil, fmt.Errorf("tiktoken reserved token count %d is out of range", reserved)
	}
	t := &Tokenizer{
		vocab: &Vocabulary{
			Values:  make([]string, len(lines)+reserved),
			Reverse: make(map[string]int32, len(lines)),
			BOS:     -1,
			PAD:     -1,
		},
		pretokenizer:  []pretokenizer{split},
		ignoreMerges:  true,
		specialTokens: make(map[string]int32, reserved),
	}

	for i, line := range lines {
		fields := bytes.Fields(line)
		if len(fields) != 2 {
			return nil, fmt.Errorf("invalid tiktoken entry at line %d", i+1)
		}
		rank, err := strconv.Atoi(string(fields[1]))
		if err != nil || rank < 0 || rank >= len(lines) {
			return nil, fmt.Errorf("invalid tiktoken rank at line %d", i+1)
		}
		if err := t.addRank(rank, string(fields[0])); err != nil {
			return nil, fmt.Errorf("invalid tiktoken entry at line %d: %w", i+1, err)
		}
	}
	if err := t.compileRanks(); err != nil {
		return nil, fmt.Errorf("tiktoken: %w", err)
	}

	var metadata struct {
		AddedTokens map[int]struct {
			Content string `json:"content"`
		} `json:"added_tokens_decoder"`
	}
	if err := json.Unmarshal(config.TokenizerConfigJSON, &metadata); err != nil {
		return nil, fmt.Errorf("read tiktoken special tokens: %w", err)
	}
	for id, entry := range metadata.AddedTokens {
		if id < len(lines) || id >= len(t.vocab.Values) || entry.Content == "" {
			return nil, fmt.Errorf("invalid tiktoken special token ID %d", id)
		}
	}
	for id := len(lines); id < len(t.vocab.Values); id++ {
		value := metadata.AddedTokens[id].Content
		if value == "" {
			value = fmt.Sprintf("<|reserved_token_%d|>", id)
		}
		if _, exists := t.specialTokens[value]; exists {
			return nil, fmt.Errorf("duplicate tiktoken special token %q", value)
		}
		t.vocab.Values[id] = value
		t.specialTokens[value] = int32(id)
		t.specialTokenMatcher.add(value, value, addedTokenOptions{})
	}
	applySpecialTokenConfig(t, config)
	t.prepare()
	return t, nil
}

// addRank adds an entry of a native vocabulary, whose text is in base64.
func (t *Tokenizer) addRank(id int, text string) error {
	raw, err := base64.StdEncoding.DecodeString(text)
	if err != nil {
		return err
	}
	token := string(raw)
	if _, ok := t.vocab.Reverse[token]; ok || token == "" || t.vocab.Values[id] != "" {
		return errors.New("duplicate token or rank")
	}
	t.vocab.Values[id], t.vocab.Reverse[token] = token, int32(id)
	t.maxTokenBytes = max(t.maxTokenBytes, len(token))
	return nil
}

// compileRanks finds the merge rules before special tokens are added. Native
// vocabularies assign every valid split of a token the rank of that token.
func (t *Tokenizer) compileRanks() error {
	v := t.vocab
	for b := range v.byteIDs {
		id, ok := v.Reverse[string([]byte{byte(b)})]
		if !ok {
			return fmt.Errorf("vocabulary is missing byte 0x%02x", b)
		}
		v.byteIDs[b] = id
	}
	rules := make([][][3]int32, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for w := range rules {
		wg.Go(func() {
			batch := make([][3]int32, 0, 2*len(v.Reverse)/len(rules))
			for id := w; id < len(v.Values); id += len(rules) {
				token := v.Values[id]
				for i := 1; i < len(token); i++ {
					if left, ok := v.Reverse[token[:i]]; ok {
						if right, ok := v.Reverse[token[i:]]; ok {
							batch = append(batch, [3]int32{left, right, int32(id)})
						}
					}
				}
			}
			rules[w] = batch
		})
	}
	wg.Wait()
	v.mergeRules = make(map[[2]int32]bpeMerge, 2*len(v.Reverse))
	for _, batch := range rules {
		for _, r := range batch {
			v.mergeRules[[2]int32{r[0], r[1]}] = bpeMerge{rank: r[2], id: r[2]}
		}
	}
	return nil
}
