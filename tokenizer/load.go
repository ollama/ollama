package tokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unicode/utf8"
)

// TokenizerConfig holds optional configuration data that can be passed to LoadFromBytesWithConfig.
type TokenizerConfig struct {
	TokenizerConfigJSON  []byte // tokenizer_config.json content
	GenerationConfigJSON []byte // generation_config.json content
	SpecialTokensMapJSON []byte // special_tokens_map.json content
	ConfigJSON           []byte // config.json content
}

// LoadFromBytes loads a tokenizer from tokenizer.json bytes.
// This is useful when loading from blob storage where the file content is already in memory.
// Note: This won't load special token config from companion files. Use LoadFromBytesWithConfig
// to provide tokenizer_config.json data for proper PAD/EOS token loading.
func LoadFromBytes(data []byte) (*Tokenizer, error) {
	return loadFromTokenizerJSON(data)
}

// LoadFromBytesWithConfig loads a tokenizer from tokenizer.json bytes with additional config files.
// This is useful when loading from blob storage where companion config files are also blobs.
func LoadFromBytesWithConfig(data []byte, config *TokenizerConfig) (*Tokenizer, error) {
	t, err := loadFromTokenizerJSON(data)
	if err != nil {
		return nil, err
	}

	if config != nil {
		applySpecialTokenConfig(t, config)
	}
	return t, nil
}

// loadFromTokenizerJSON parses tokenizer.json content from bytes.
func loadFromTokenizerJSON(data []byte) (*Tokenizer, error) {
	var raw struct {
		Model struct {
			Type         string           `json:"type"` // "BPE"
			IgnoreMerges bool             `json:"ignore_merges"`
			Vocab        map[string]int32 `json:"vocab"`
			Merges       json.RawMessage  `json:"merges"` // Can be []string or [][]string (BPE only)
		} `json:"model"`
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
		Normalizer   struct {
			Type    string `json:"type"`
			Pattern struct {
				String *string `json:"String"`
			} `json:"pattern"`
			Content string `json:"content"`
		} `json:"normalizer"`
		Decoder     decoderConfig `json:"decoder"`
		AddedTokens []struct {
			addedTokenOptions
			ID         int32  `json:"id"`
			Content    string `json:"content"`
			Special    bool   `json:"special"`
			Normalized bool   `json:"normalized"`
		} `json:"added_tokens"`
	}

	// Most object keys belong to the vocabulary. Use a capacity hint so
	// decoding hundreds of thousands of entries doesn't repeatedly rehash.
	raw.Model.Vocab = make(map[string]int32, min(len(data)/6, bytes.Count(data, []byte{':'})))
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("failed to parse tokenizer: %w", err)
	}

	// Covers SentencePiece and BPE models
	if raw.Model.Type != "BPE" {
		return nil, fmt.Errorf("unsupported tokenizer type: %s", raw.Model.Type)
	}

	// Token IDs can be sparse. Size the table once, including added tokens,
	// so consecutive added IDs don't each copy the entire vocabulary.
	size := len(raw.Model.Vocab)
	for _, id := range raw.Model.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("negative vocabulary token ID %d", id)
		}
		size = max(size, int(id)+1)
	}
	for _, tok := range raw.AddedTokens {
		if tok.Content == "" {
			continue
		}
		if tok.ID < 0 {
			return nil, fmt.Errorf("negative added token ID %d", tok.ID)
		}
		size = max(size, int(tok.ID)+1)
	}

	t := &Tokenizer{
		vocab: &Vocabulary{
			Values:  make([]string, size),
			Reverse: raw.Model.Vocab,
			BOS:     -1,
			PAD:     -1,
		},
		specialTokens: make(map[string]int32, len(raw.AddedTokens)),
	}

	byteLevel := raw.Decoder.Type == "ByteLevel"
	if raw.Decoder.Type == "Sequence" {
		for _, dec := range raw.Decoder.Decoders {
			switch dec.Type {
			case "ByteLevel":
				byteLevel = true
			case "Replace":
				if dec.Pattern.String == "▁" {
					t.typ = TokenizerSentencePiece
				}
			}
		}
	}

	t.normalizeNFC = raw.Normalizer.Type == "NFC"
	t.normalizeSpaces = raw.Normalizer.Type == "Replace" && raw.Normalizer.Pattern.String != nil && *raw.Normalizer.Pattern.String == " " && raw.Normalizer.Content == "▁"
	t.ignoreMerges = raw.Model.IgnoreMerges
	var pre struct {
		Type string `json:"type"`
		metaspace
	}
	if len(raw.PreTokenizer) > 0 {
		if err := json.Unmarshal(raw.PreTokenizer, &pre); err != nil {
			return nil, fmt.Errorf("failed to parse pre_tokenizer: %w", err)
		}
	}
	if pre.Type == "Metaspace" {
		if pre.Replacement != "▁" || (pre.PrependScheme != "always" && pre.PrependScheme != "first" && pre.PrependScheme != "never") {
			return nil, fmt.Errorf("unsupported Metaspace pretokenizer: %s", raw.PreTokenizer)
		}
		t.metaspace = &pre.metaspace
		t.typ = TokenizerSentencePiece
	}
	if t.typ == TokenizerBPE {
		var err error
		t.pretokenizer, err = loadPretokenizers(raw.PreTokenizer)
		if err != nil {
			return nil, err
		}
	}

	// Decoding the vocabulary and compiling merge rules both read the
	// original spellings. Their output tables are independent.
	var decoded strings.Builder
	var wg sync.WaitGroup
	wg.Go(func() {
		if t.typ == TokenizerSentencePiece && !t.ignoreMerges && (t.metaspace == nil || !t.metaspace.Split) {
			t.spaceJoins = make(map[[2]rune]bool)
		}
		for token, id := range raw.Model.Vocab {
			if t.typ == TokenizerSentencePiece && t.ignoreMerges {
				t.maxTokenBytes = max(t.maxTokenBytes, len(token))
			}
			if t.spaceJoins != nil {
				if t.vocab.Values[id] != "" {
					// Aliased IDs can merge under another spelling.
					t.spaceJoins = nil
				} else {
					t.recordSpaceJoins(token)
				}
			}
			t.vocab.Values[id] = t.decodeToken(token, &decoded, byteLevel)
		}
	})
	err := t.vocab.loadMerges(raw.Model.Merges)
	wg.Wait()
	if err != nil {
		return nil, fmt.Errorf("failed to parse merges: %w", err)
	}

	initByteTokens(t)
	if t.typ == TokenizerBPE && !t.ignoreMerges {
		// All further lookups use byte IDs and compiled merge rules.
		t.vocab.Reverse = nil
	}

	// All added tokens bypass BPE, including those without the special flag.
	for _, tok := range raw.AddedTokens {
		if tok.Content == "" {
			continue
		}
		t.vocab.Values[tok.ID] = t.decodeToken(tok.Content, &decoded, byteLevel)
		t.specialTokens[tok.Content] = tok.ID
	}

	// Hugging Face gives special tokens precedence when normalization maps
	// different added-token spellings to the same pattern.
	for _, special := range []bool{true, false} {
		for _, tok := range raw.AddedTokens {
			if tok.Special != special || tok.Content == "" {
				continue
			}
			matcher, pattern := &t.specialTokenMatcher, tok.Content
			if tok.Normalized {
				matcher, pattern = &t.normalizedTokenMatcher, t.normalize(pattern)
			}
			matcher.add(pattern, tok.Content, tok.addedTokenOptions)
			// A worker must see the whitespace following an rstrip token.
			if last := pattern[len(pattern)-1]; tok.RStrip && last < utf8.RuneSelf {
				t.stripAfter[last] = true
			}
		}
	}

	// When nothing needs to inspect normalized text, map ASCII space to
	// the SentencePiece marker during symbol lookup instead of copying s.
	if t.typ == TokenizerSentencePiece && t.normalizeSpaces && t.metaspace == nil &&
		!t.ignoreMerges && t.normalizedTokenMatcher.first == nil {
		t.inlineSpaces = true
		t.vocab.byteIDs[' '] = t.vocab.runeID('▁')
	}
	t.preparePieces()
	return t, nil
}

// Compile merge rules into token ID pairs once. Only rules whose result
// is in the vocabulary can produce a token.
func (v *Vocabulary) loadMerges(data json.RawMessage) error {
	if len(data) == 0 {
		return nil
	}
	// Choose the JSON shape up front to avoid parsing a large array of
	// pairs twice. Delimiter counts are hints for the initial capacities.
	if data[0] == '[' && bytes.HasPrefix(bytes.TrimSpace(data[1:]), []byte("[")) {
		pairs := make([][]string, 0, min(len(data)/8, bytes.Count(data, []byte{'['})))
		if err := json.Unmarshal(data, &pairs); err != nil {
			return err
		}
		for _, pair := range pairs {
			if len(pair) != 2 {
				return fmt.Errorf("expected merge pair of length 2, got %d", len(pair))
			}
		}
		v.compileMerges(len(pairs), func(i int) (string, string) { return pairs[i][0], pairs[i][1] })
	} else {
		merges := make([]string, 0, min(len(data)/3, bytes.Count(data, []byte{','})+1))
		if err := json.Unmarshal(data, &merges); err != nil {
			return err
		}
		v.compileMerges(len(merges), func(i int) (string, string) {
			left, right, _ := strings.Cut(merges[i], " ")
			return left, right
		})
	}
	return nil
}

func (v *Vocabulary) compileMerges(n int, pair func(int) (string, string)) {
	// Resolve model spellings independently, then insert in rank order so
	// duplicate rules retain the last rank.
	type rule struct {
		key [2]int32
		id  int32
	}
	rules := make([]rule, n)
	resolve := func(start, end int) {
		// Reuse the lookup buffer even for long UTF-8 spellings.
		joined := make([]byte, 0, 64)
		for i := start; i < end; i++ {
			left, right := pair(i)
			rules[i].id = -1
			if left == "" || right == "" {
				continue
			}
			joined = append(joined[:0], left...)
			joined = append(joined, right...)
			id, ok := v.Reverse[string(joined)]
			if !ok {
				continue
			}
			l, lok := v.mergeID(left)
			r, rok := v.mergeID(right)
			if lok && rok {
				rules[i] = rule{[2]int32{l, r}, id}
			}
		}
	}
	// Each rule requires three string lookups in the vocabulary. Only
	// distribute that work for large merge lists.
	const minRulesPerWorker = 32 * 1024
	workers := min(runtime.GOMAXPROCS(0), n/minRulesPerWorker)
	if workers < 2 {
		resolve(0, n)
	} else {
		var wg sync.WaitGroup
		for i := range workers {
			wg.Go(func() { resolve(i*n/workers, (i+1)*n/workers) })
		}
		wg.Wait()
	}
	v.mergeRules = make(map[[2]int32]bpeMerge, n)
	for rank, rule := range rules {
		if rule.id >= 0 {
			v.mergeRules[rule.key] = bpeMerge{rank: int32(rank), id: rule.id}
		}
	}
}

func (v *Vocabulary) mergeID(s string) (int32, bool) {
	if id, ok := v.Reverse[s]; ok {
		return id, true
	}
	// An unknown single rune can still participate in a merge.
	r, size := utf8.DecodeRuneInString(s)
	return ^r, size == len(s)
}

func applySpecialTokenConfig(t *Tokenizer, config *TokenizerConfig) {
	parseTokenIDs := func(v interface{}) []int32 {
		switch val := v.(type) {
		case float64:
			return []int32{int32(val)}
		case []interface{}:
			ids := make([]int32, 0, len(val))
			for _, id := range val {
				if f, ok := id.(float64); ok {
					ids = append(ids, int32(f))
				}
			}
			return ids
		}
		return nil
	}

	// Priority 1: generation_config.json
	if len(config.GenerationConfigJSON) > 0 {
		var genConfig struct {
			EOSTokenID interface{} `json:"eos_token_id"`
			BOSTokenID interface{} `json:"bos_token_id"`
		}
		if err := json.Unmarshal(config.GenerationConfigJSON, &genConfig); err == nil {
			if ids := parseTokenIDs(genConfig.EOSTokenID); len(ids) > 0 {
				t.vocab.EOS = ids
			}
			if ids := parseTokenIDs(genConfig.BOSTokenID); len(ids) > 0 {
				t.vocab.BOS = ids[0]
			}
		}
	}

	// Priority 2: config.json
	if len(config.ConfigJSON) > 0 && (len(t.vocab.EOS) == 0 || t.vocab.BOS < 0) {
		var modelConfig struct {
			EOSTokenID interface{} `json:"eos_token_id"`
			BOSTokenID interface{} `json:"bos_token_id"`
		}
		if err := json.Unmarshal(config.ConfigJSON, &modelConfig); err == nil {
			if len(t.vocab.EOS) == 0 {
				if ids := parseTokenIDs(modelConfig.EOSTokenID); len(ids) > 0 {
					t.vocab.EOS = ids
				}
			}
			if t.vocab.BOS < 0 {
				if ids := parseTokenIDs(modelConfig.BOSTokenID); len(ids) > 0 {
					t.vocab.BOS = ids[0]
				}
			}
		}
	}

	// Priority 3: tokenizer_config.json
	if len(config.TokenizerConfigJSON) > 0 {
		var tokConfig struct {
			BOSToken    interface{} `json:"bos_token"`
			EOSToken    interface{} `json:"eos_token"`
			PADToken    interface{} `json:"pad_token"`
			AddBOSToken *bool       `json:"add_bos_token"`
			AddEOSToken *bool       `json:"add_eos_token"`
		}
		if err := json.Unmarshal(config.TokenizerConfigJSON, &tokConfig); err == nil {
			if t.vocab.BOS < 0 {
				if bosStr := extractTokenString(tokConfig.BOSToken); bosStr != "" {
					if id, ok := t.specialTokens[bosStr]; ok {
						t.vocab.BOS = id
					}
				}
			}
			if len(t.vocab.EOS) == 0 {
				if eosStr := extractTokenString(tokConfig.EOSToken); eosStr != "" {
					if id, ok := t.specialTokens[eosStr]; ok {
						t.vocab.EOS = []int32{id}
					}
				}
			}
			if t.vocab.PAD < 0 {
				if padStr := extractTokenString(tokConfig.PADToken); padStr != "" {
					if id, ok := t.specialTokens[padStr]; ok {
						t.vocab.PAD = id
					}
				}
			}
			if tokConfig.AddBOSToken != nil {
				t.vocab.AddBOS = *tokConfig.AddBOSToken
			}
			if tokConfig.AddEOSToken != nil {
				t.vocab.AddEOS = *tokConfig.AddEOSToken
			}
		}
	}

	// Priority 4: special_tokens_map.json
	if len(config.SpecialTokensMapJSON) > 0 {
		var tokensMap map[string]interface{}
		if err := json.Unmarshal(config.SpecialTokensMapJSON, &tokensMap); err == nil {
			if t.vocab.BOS < 0 {
				if bosStr := extractTokenString(tokensMap["bos_token"]); bosStr != "" {
					if id, ok := t.specialTokens[bosStr]; ok {
						t.vocab.BOS = id
					}
				}
			}
			if len(t.vocab.EOS) == 0 {
				if eosStr := extractTokenString(tokensMap["eos_token"]); eosStr != "" {
					if id, ok := t.specialTokens[eosStr]; ok {
						t.vocab.EOS = []int32{id}
					}
				}
			}
			if t.vocab.PAD < 0 {
				if padStr := extractTokenString(tokensMap["pad_token"]); padStr != "" {
					if id, ok := t.specialTokens[padStr]; ok {
						t.vocab.PAD = id
					}
				}
			}
		}
	}
}

// extractTokenString extracts the token string from various formats used in HuggingFace configs.
// Tokens can be represented as:
//   - string: "token"
//   - object: {"content": "token", ...}
func extractTokenString(v interface{}) string {
	if v == nil {
		return ""
	}
	// Direct string
	if s, ok := v.(string); ok {
		return s
	}
	// Object with content field
	if m, ok := v.(map[string]interface{}); ok {
		if content, ok := m["content"].(string); ok {
			return content
		}
	}
	return ""
}

type decoderConfig struct {
	Type     string `json:"type"`
	Decoders []struct {
		Type    string `json:"type"`
		Pattern struct {
			String string `json:"String"`
		} `json:"pattern"`
	} `json:"decoders"`
}

// Cache input symbols and the optional <0xNN> fallback separately. A missing
// symbol may still merge, so fallback is deferred until all merges finish.
func initByteTokens(t *Tokenizer) {
	const hex = "0123456789ABCDEF"
	fallback := []byte("<0x00>")
	for b, r := range byteToRune {
		if t.typ == TokenizerSentencePiece {
			r = rune(b)
		}
		t.vocab.byteIDs[b], _ = t.vocab.mergeID(string(r))

		fallback[3], fallback[4] = hex[b>>4], hex[b&15]
		id, ok := t.vocab.Reverse[string(fallback)]
		if !ok {
			id = -1
		}
		t.vocab.byteTokens[b] = id
	}
	if t.typ == TokenizerBPE && t.ignoreMerges {
		t.prepareWholeTokens()
	}
}

// Once merge rules and byte IDs have been resolved, the reverse map is
// only used for whole-token matches. Convert the byte alphabet once here
// instead of converting the input on every cache miss.
func (t *Tokenizer) prepareWholeTokens() {
	v := t.vocab
	raw := make(map[string]int32, len(v.Reverse))
	var buf []byte
token:
	for spelling, id := range v.Reverse {
		buf = buf[:0]
		for _, r := range spelling {
			b, ok := decodeByteLevelRune(r)
			if !ok {
				// A literal marker outside the byte alphabet can't match.
				continue token
			}
			buf = append(buf, b)
		}
		// Reuse the decoded spelling unless an aliased ID or a decoder
		// without ByteLevel (which drops NUL) changed the bytes.
		text := v.Values[id]
		if text != string(buf) {
			text = string(buf)
		}
		raw[text] = id
		t.maxTokenBytes = max(t.maxTokenBytes, len(text))
	}
	v.Reverse = raw
}
