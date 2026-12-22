// Package tokenizer loads byte-level and SentencePiece-style BPE tokenizers
// from Hugging Face tokenizer.json files.
package tokenizer

// TokenizerType identifies the tokenization algorithm
type TokenizerType int

const (
	TokenizerBPE           TokenizerType = iota // GPT-2 style byte-level BPE
	TokenizerSentencePiece                      // SentencePiece with ▁ for spaces
)

// Vocabulary holds the tokenizer vocabulary and merges
type Vocabulary struct {
	Values  []string
	Reverse map[string]int32

	BOS    int32
	EOS    []int32 // Multiple EOS tokens supported (e.g., Gemma has <eos> and <end_of_turn>)
	PAD    int32   // Padding token (often <|endoftext|> or <pad>)
	AddBOS bool
	AddEOS bool

	// Precomputed byte token IDs for <0xNN> fallback (256 entries, -1 if not found)
	byteTokens [256]int32
	byteIDs    [256]int32 // GPT-2 byte alphabet or SentencePiece Latin-1 symbols
	mergeRules map[[2]int32]bpeMerge
	filter     [1 << 14]uint64 // see pairHash
	early      *[256][256]earlyPair
	aliased    bool // some ID has two spellings
}

// Tokenizer handles BPE and SentencePiece tokenization
type Tokenizer struct {
	pieces                 *pieceCache
	vocab                  *Vocabulary
	pretokenizer           []pretokenizer
	specialTokens          map[string]int32 // Special tokens for direct lookup
	specialTokenMatcher    addedTokenMatcher
	normalizedTokenMatcher addedTokenMatcher
	typ                    TokenizerType // Algorithm type
	normalizeNFC           bool
	normalizeSpaces        bool
	inlineSpaces           bool
	ignoreMerges           bool
	maxTokenBytes          int
	metaspace              *metaspace
	spaceJoins             map[[2]rune]bool
	stripAfter             [256]bool // last bytes of tokens that can consume the whitespace after them
	stripBefore            [256]bool // first bytes of tokens that can consume the whitespace before them
}

type metaspace struct {
	Replacement   string `json:"replacement"`
	PrependScheme string `json:"prepend_scheme"`
	Split         bool   `json:"split"`
}

// GPT-2 preserves printable bytes and maps the rest to consecutive runes
// starting at U+0100. Build both directions from the same alphabet.
var (
	byteToRune [256]rune
	runeToByte [2 * len(byteToRune)]byte
)

func init() {
	next := rune(256)
	for b := range byteToRune {
		r := rune(b)
		if b <= 0x20 || b >= 0x7f && b <= 0xa0 || b == 0xad {
			r = next
			next++
		}
		byteToRune[b] = r
		runeToByte[r] = byte(b)
	}
}

func decodeByteLevelRune(r rune) (byte, bool) {
	if uint(r) >= uint(len(runeToByte)) {
		return 0, false
	}
	b := runeToByte[r]
	return b, byteToRune[b] == r
}

// VocabSize returns the vocabulary size
func (t *Tokenizer) VocabSize() int {
	return len(t.vocab.Values)
}

// BOS returns the beginning of sequence token ID
func (t *Tokenizer) BOS() int32 {
	return t.vocab.BOS
}

// AddBOS returns whether a BOS token should be prepended during encoding.
func (t *Tokenizer) AddBOS() bool {
	return t.vocab.AddBOS
}

// EOS returns the first end of sequence token ID (for backwards compatibility)
func (t *Tokenizer) EOS() int32 {
	if len(t.vocab.EOS) > 0 {
		return t.vocab.EOS[0]
	}
	return -1
}

// EOSTokens returns all end of sequence token IDs
func (t *Tokenizer) EOSTokens() []int32 {
	return t.vocab.EOS
}

// PAD returns the padding token ID, or -1 if not set
func (t *Tokenizer) PAD() int32 {
	return t.vocab.PAD
}

// IsEOS returns true if the token ID is an end of sequence token
func (t *Tokenizer) IsEOS(id int32) bool {
	for _, eos := range t.vocab.EOS {
		if id == eos {
			return true
		}
	}
	return false
}

// GetSpecialToken returns the token ID for a special token string
func (t *Tokenizer) GetSpecialToken(name string) (int32, bool) {
	id, ok := t.specialTokens[name]
	return id, ok
}
