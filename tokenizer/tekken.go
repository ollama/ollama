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
		SpecialTokens []struct {
			Rank     int    `json:"rank"`
			TokenStr string `json:"token_str"`
		} `json:"special_tokens"`
	}
	rest, vocab, err := scanTekken(data)
	if err == nil {
		err = json.Unmarshal(rest, &src)
	}
	if err != nil {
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
	if numSpecial < len(src.SpecialTokens) || numSpecial > maxTekkenSpecialTokens || numRanks <= 0 || numRanks > len(vocab) {
		return nil, fmt.Errorf("tekken.json: invalid vocabulary size %d with %d special tokens and %d ranks", size, numSpecial, len(vocab))
	}

	split, err := compileSplit(cfg.Pattern, "Isolated", false)
	if err != nil {
		return nil, err
	}
	t := &Tokenizer{
		vocab: &Vocabulary{
			Values:  make([]string, size),
			Reverse: make(map[string]int32, numRanks),
			BOS:     -1,
			PAD:     -1,
		},
		pretokenizer:  []pretokenizer{split},
		ignoreMerges:  true,
		specialTokens: make(map[string]int32, numSpecial),
	}

	for _, entry := range vocab {
		if entry.rank >= numRanks {
			continue // Ranks past the model's vocabulary are never produced.
		}
		raw, err := base64.StdEncoding.DecodeString(entry.token)
		if err != nil || entry.rank < 0 {
			return nil, fmt.Errorf("tekken.json: invalid vocabulary entry %d", entry.rank)
		}
		var encoded strings.Builder
		for _, b := range raw {
			encoded.WriteRune(byteToRune[b])
		}
		value := encoded.String()
		id := int32(numSpecial + entry.rank)
		if t.vocab.Values[id] != "" {
			return nil, fmt.Errorf("tekken.json: duplicate rank %d", entry.rank)
		}
		if _, exists := t.vocab.Reverse[value]; exists {
			return nil, fmt.Errorf("tekken.json: duplicate token at rank %d", entry.rank)
		}
		t.vocab.Values[id] = string(raw)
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
		t.specialTokenMatcher.add(value, value, addedTokenOptions{})
	}

	t.compileRankMerges()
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
	t.preparePieces()
	return t, nil
}
