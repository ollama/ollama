package tokenizer

import (
	"strconv"
	"strings"
	"unicode/utf8"
)

// Decode converts token IDs back to text. Individual pieces can contain
// incomplete UTF-8 sequences, so concatenate their bytes verbatim.
func (t *Tokenizer) Decode(ids []int32) string {
	values := t.vocab.Values
	if len(ids) == 1 && uint(ids[0]) < uint(len(values)) {
		return values[ids[0]]
	}

	var size int
	for _, id := range ids {
		if uint(id) < uint(len(values)) {
			size += len(values[id])
		}
	}
	var sb strings.Builder
	sb.Grow(size)
	for _, id := range ids {
		if uint(id) < uint(len(values)) {
			sb.WriteString(values[id])
		}
	}
	return sb.String()
}

func (t *Tokenizer) decodeToken(token string, buf *strings.Builder, byteLevel bool) string {
	if t.typ == TokenizerSentencePiece {
		if len(token) == 6 && strings.HasPrefix(token, "<0x") && token[5] == '>' {
			if v, err := strconv.ParseUint(token[3:5], 16, 8); err == nil {
				return string([]byte{byte(v)})
			}
		}
		return strings.ReplaceAll(token, "▁", " ")
	}

	// ASCII tokens can share their original storage.
	for i, r := range token {
		if r < utf8.RuneSelf {
			if byteToRune[r] != r {
				return token
			}
			continue
		}
		// Pack transformed pieces into small blocks instead of allocating
		// once per token. A decoded byte-level piece cannot grow in bytes.
		if buf.Cap()-buf.Len() < len(token) {
			buf.Reset()
			buf.Grow(max(4096, len(token)))
		}
		start := buf.Len()
		buf.WriteString(token[:i])
		for _, r := range token[i:] {
			b, ok := decodeByteLevelRune(r)
			if !ok {
				// A marker outside the byte alphabet is literal in its entirety.
				return token
			}
			if b == 0 && !byteLevel {
				// GGML drops NUL when no ByteLevel decoder is configured.
				continue
			}
			buf.WriteByte(b)
		}
		return buf.String()[start:]
	}
	return token
}
