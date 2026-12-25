package tokenizer

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
)

// maxTekkenSpecialTokens bounds default_num_special_tokens; Mistral's
// tokenizers reserve 1,000.
const maxTekkenSpecialTokens = 1 << 16

// LoadTekken loads a Mistral tekken.json tokenizer: byte-pair ranks whose
// order is also the merge order, preceded in ID space by the special tokens.
// Token ID i < numSpecial is special token i; ID numSpecial + r is rank r.
func LoadTekken(data []byte) (*Tokenizer, error) {
	var src struct {
		Config struct {
			Pattern          string `json:"pattern"`
			NumVocabTokens   int    `json:"num_vocab_tokens"`
			DefaultVocabSize int    `json:"default_vocab_size"`
			NumSpecialTokens int    `json:"default_num_special_tokens"`
		} `json:"config"`
		Vocab []struct {
			Rank       int    `json:"rank"`
			TokenBytes string `json:"token_bytes"`
		} `json:"vocab"`
		SpecialTokens []struct {
			Rank     int    `json:"rank"`
			TokenStr string `json:"token_str"`
		} `json:"special_tokens"`
	}
	if err := json.Unmarshal(data, &src); err != nil {
		return nil, fmt.Errorf("parse tekken.json: %w", err)
	}
	cfg := src.Config
	size := cfg.DefaultVocabSize
	if size == 0 {
		size = cfg.NumVocabTokens
	}
	numSpecial := cfg.NumSpecialTokens
	numRanks := size - numSpecial
	// The vocabulary list bounds the ranks; this bounds the special IDs, so a
	// config field cannot size the tables on its own.
	if numSpecial < len(src.SpecialTokens) || numSpecial > maxTekkenSpecialTokens || numRanks <= 0 || numRanks > len(src.Vocab) {
		return nil, fmt.Errorf("tekken.json: invalid vocabulary size %d with %d special tokens and %d ranks", size, numSpecial, len(src.Vocab))
	}

	split, err := compileSplit(cfg.Pattern, "Isolated", false)
	if err != nil {
		return nil, err
	}
	t := &Tokenizer{
		vocab: &Vocabulary{
			Values:  make([]string, size),
			Reverse: make(map[string]int32, numRanks),
			Merges:  make(map[string]int, numRanks),
			BOS:     -1,
			PAD:     -1,
		},
		pretokenizer:     []pretokenizer{split},
		ignoreMerges:     true,
		nativeRankCount:  numRanks,
		nativeRankOffset: numSpecial,
		specialTokens:    make(map[string]int32, numSpecial),
	}

	for _, entry := range src.Vocab {
		if entry.Rank >= numRanks {
			continue // Ranks past the model's vocabulary are never produced.
		}
		raw, err := base64.StdEncoding.DecodeString(entry.TokenBytes)
		if err != nil || entry.Rank < 0 {
			return nil, fmt.Errorf("tekken.json: invalid vocabulary entry %d", entry.Rank)
		}
		var encoded strings.Builder
		for _, b := range raw {
			encoded.WriteRune(byteToRune[b])
		}
		value := encoded.String()
		id := int32(numSpecial + entry.Rank)
		if t.vocab.Values[id] != "" {
			return nil, fmt.Errorf("tekken.json: duplicate rank %d", entry.Rank)
		}
		if _, exists := t.vocab.Reverse[value]; exists {
			return nil, fmt.Errorf("tekken.json: duplicate token at rank %d", entry.Rank)
		}
		t.vocab.Values[id] = value
		t.vocab.Reverse[value] = id
	}
	for b, r := range byteToRune {
		if _, ok := t.vocab.Reverse[string(r)]; !ok {
			return nil, fmt.Errorf("tekken.json: vocabulary is missing byte 0x%02x", b)
		}
	}

	for _, special := range src.SpecialTokens {
		if special.Rank < 0 || special.Rank >= numSpecial || special.TokenStr == "" || t.vocab.Values[special.Rank] != "" {
			return nil, fmt.Errorf("tekken.json: invalid special token %d", special.Rank)
		}
		t.vocab.Values[special.Rank] = special.TokenStr
	}
	for id := range numSpecial {
		value := t.vocab.Values[id]
		if value == "" {
			value = fmt.Sprintf("<SPECIAL_%d>", id)
			t.vocab.Values[id] = value
		}
		t.specialTokens[value] = int32(id)
		t.specialTokenMatcher.add(value, value)
	}

	// Every valid split of a rank merges at that rank, as in LoadTiktoken.
	for id := numSpecial; id < size; id++ {
		value := t.vocab.Values[id]
		for split := range value {
			if split == 0 {
				continue
			}
			left, right := value[:split], value[split:]
			if _, ok := t.vocab.Reverse[left]; !ok {
				continue
			}
			if _, ok := t.vocab.Reverse[right]; ok {
				t.vocab.Merges[left+" "+right] = id
			}
		}
	}
	initByteTokens(t)
	bos, okBOS := t.specialTokens["<s>"]
	eos, okEOS := t.specialTokens["</s>"]
	if !okBOS || !okEOS {
		return nil, fmt.Errorf("tekken.json: special tokens lack <s> or </s>")
	}
	t.vocab.BOS = bos
	t.vocab.EOS = []int32{eos}
	if pad, ok := t.specialTokens["<pad>"]; ok {
		t.vocab.PAD = pad
	}
	// Build now so the first request does not pay for it.
	t.vocab.buildMergeIndex()
	return t, nil
}
