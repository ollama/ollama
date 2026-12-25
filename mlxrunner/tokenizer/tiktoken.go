package tokenizer

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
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
		pretokenizer:    []pretokenizer{split},
		ignoreMerges:    true,
		nativeRankCount: len(lines),
		specialTokens:   make(map[string]int32, reserved),
	}

	for i, line := range lines {
		fields := bytes.Fields(line)
		if len(fields) != 2 {
			return nil, fmt.Errorf("invalid tiktoken entry at line %d", i+1)
		}
		rank, err := strconv.Atoi(string(fields[1]))
		if err != nil || rank < 0 || rank >= len(lines) || t.vocab.Values[rank] != "" {
			return nil, fmt.Errorf("invalid or duplicate tiktoken rank at line %d", i+1)
		}
		raw, err := base64.StdEncoding.DecodeString(string(fields[0]))
		if err != nil {
			return nil, fmt.Errorf("invalid tiktoken token at line %d", i+1)
		}
		var encoded strings.Builder
		for _, b := range raw {
			encoded.WriteRune(byteToRune[b])
		}
		value := encoded.String()
		if _, exists := t.vocab.Reverse[value]; exists {
			return nil, fmt.Errorf("duplicate tiktoken token at line %d", i+1)
		}
		t.vocab.Values[rank] = value
		t.vocab.Reverse[value] = int32(rank)
	}
	for b, r := range byteToRune {
		if _, ok := t.vocab.Reverse[string(r)]; !ok {
			return nil, fmt.Errorf("tiktoken vocabulary is missing byte 0x%02x", b)
		}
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
		t.specialTokenMatcher.add(value, value)
	}
	// Every valid split has the rank of its joined token. Build the pairs
	// once so native ranks use the same merge loop as other BPE tokenizers.
	t.vocab.Merges = make(map[string]int, len(lines))
	for rank, value := range t.vocab.Values[:len(lines)] {
		for split := range value {
			if split == 0 {
				continue
			}
			left, right := value[:split], value[split:]
			if _, ok := t.vocab.Reverse[left]; !ok {
				continue
			}
			if _, ok := t.vocab.Reverse[right]; ok {
				t.vocab.Merges[left+" "+right] = rank
			}
		}
	}
	initByteTokens(t)
	loadSpecialTokenConfigFromBytes(t, config)
	// Build now so the first request does not pay for it.
	t.vocab.buildMergeIndex()
	return t, nil
}

func (t *Tokenizer) decodeTiktoken(ids []int32) string {
	var text strings.Builder
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.vocab.Values) {
			continue
		}
		token := t.vocab.Values[id]
		if int(id) < t.nativeRankOffset || int(id) >= t.nativeRankOffset+t.nativeRankCount {
			text.WriteString(token)
			continue
		}
		for _, value := range token {
			if b, ok := decodeByteLevelRune(value); ok {
				text.WriteByte(b)
			}
		}
	}
	return text.String()
}
