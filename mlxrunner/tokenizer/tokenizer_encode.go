package tokenizer

import (
	"runtime"
	"strings"
	"sync"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

const (
	encodeParallelMinInputBytes      = 4 * 1024
	encodeParallelMinChunksPerWorker = 8
)

type encodeChunk struct {
	text      string
	isSpecial bool
}

func (t *Tokenizer) normalize(s string) string {
	if t.normalizeNFC {
		s = norm.NFC.String(s)
	}
	if t.normalizeSpaces {
		s = strings.ReplaceAll(s, " ", "▁")
	}
	return s
}

func (t *Tokenizer) forEachPartChunk(part string, fn func(encodeChunk)) {
	if t.pretokenizer == nil {
		if t.metaspace != nil && t.metaspace.Split {
			start := 0
			for i, r := range part {
				if i > 0 && r == '▁' {
					fn(encodeChunk{text: part[start:i]})
					start = i
				}
			}
			fn(encodeChunk{text: part[start:]})
			return
		}
		fn(encodeChunk{text: part, isSpecial: false})
		return
	}

	parts := []string{part}
	for _, stage := range t.pretokenizer {
		var next []string
		for _, text := range parts {
			next = append(next, stage.split(text)...)
		}
		parts = next
	}
	for _, text := range parts {
		fn(encodeChunk{text: text})
	}
}

func (t *Tokenizer) appendEncodedChunk(ids []int32, c encodeChunk) []int32 {
	if c.isSpecial {
		if id, ok := t.specialTokens[c.text]; ok {
			return append(ids, id)
		}
		return ids
	}

	return t.encodeChunkInto(c.text, ids)
}

// EncodeLiteral preserves added-token boundaries but encodes the text in
// each span with ordinary BPE instead of substituting an added-token ID.
func (t *Tokenizer) EncodeLiteral(s string) []int32 {
	parts := t.splitAddedTokens(s)
	for i, part := range parts {
		if part.isSpecial {
			// The matcher returns the dictionary spelling, not its normalized key.
			parts[i] = encodeChunk{text: t.normalize(part.text)}
		}
	}
	return t.encodeParts(parts, len(s), false)
}

// Encode tokenizes text to token IDs.
func (t *Tokenizer) Encode(s string, addBOS bool) []int32 {
	return t.encodeParts(t.splitAddedTokens(s), len(s), addBOS)
}

// Segment is a piece of a prompt to encode. Literal text never matches added
// tokens. Tokens, if set, are Text's IDs and are used as they are.
type Segment struct {
	Text    string
	Literal bool
	Tokens  []int32
}

// EncodeSegments encodes segments as Encode would their concatenation,
// except that literal text never matches added tokens and given tokens are
// kept.
func (t *Tokenizer) EncodeSegments(segments []Segment, addBOS bool) []int32 {
	var ids []int32
	if addBOS && t.vocab.BOS >= 0 {
		ids = append(ids, t.vocab.BOS)
	}
	start := 0
	for i, seg := range segments {
		if seg.Tokens != nil {
			ids = append(ids, t.encodeTextSegments(segments[start:i])...)
			ids = append(ids, seg.Tokens...)
			start = i + 1
		}
	}
	return append(ids, t.encodeTextSegments(segments[start:])...)
}

func (t *Tokenizer) encodeTextSegments(segments []Segment) []int32 {
	var parts []encodeChunk
	inputBytes := 0
	for _, seg := range segments {
		if seg.Text == "" {
			continue
		}
		inputBytes += len(seg.Text)
		next := []encodeChunk{{text: t.normalize(seg.Text)}}
		if !seg.Literal {
			next = t.splitAddedTokens(seg.Text)
		}
		for _, part := range next {
			if n := len(parts); n > 0 && !part.isSpecial && !parts[n-1].isSpecial {
				parts[n-1].text += part.text
				// NFC isn't closed under concatenation. A leading combining mark
				// can compose with the preceding segment's last character.
				if t.normalizeNFC && !norm.NFC.PropertiesString(part.text).BoundaryBefore() {
					parts[n-1].text = norm.NFC.String(parts[n-1].text)
				}
				continue
			}
			parts = append(parts, part)
		}
	}
	return t.encodeParts(parts, inputBytes, false)
}

func (t *Tokenizer) splitAddedTokens(s string) []encodeChunk {
	// Match normalized=false tokens first so normalization cannot change their
	// identity. Normalized tokens match anywhere in the remaining text, before
	// pretokenizer prefixes are inserted.
	parts := t.specialTokenMatcher.split(s)
	for i := range parts {
		if !parts[i].isSpecial {
			parts[i].text = t.normalize(parts[i].text)
		}
	}
	if len(t.normalizedTokenMatcher.children) > 0 {
		var normalized []encodeChunk
		for _, part := range parts {
			if part.isSpecial {
				normalized = append(normalized, part)
			} else {
				normalized = append(normalized, t.normalizedTokenMatcher.split(part.text)...)
			}
		}
		parts = normalized
	}
	return parts
}

func (t *Tokenizer) encodeParts(parts []encodeChunk, inputBytes int, addBOS bool) []int32 {
	if t.metaspace != nil {
		for i, part := range parts {
			if part.isSpecial {
				continue
			}
			part.text = strings.ReplaceAll(part.text, " ", "▁")
			if (t.metaspace.PrependScheme == "always" || (t.metaspace.PrependScheme == "first" && i == 0)) && !strings.HasPrefix(part.text, "▁") {
				part.text = "▁" + part.text
			}
			parts[i] = part
		}
	}

	// Fast path: encode sequentially without materializing chunk slices.
	if inputBytes < encodeParallelMinInputBytes || runtime.GOMAXPROCS(0) == 1 {
		var ids []int32
		for _, part := range parts {
			if part.isSpecial {
				ids = t.appendEncodedChunk(ids, part)
				continue
			}
			t.forEachPartChunk(part.text, func(c encodeChunk) {
				ids = t.appendEncodedChunk(ids, c)
			})
		}

		if addBOS && t.vocab.BOS >= 0 {
			ids = append([]int32{t.vocab.BOS}, ids...)
		}
		return ids
	}

	// For large inputs collect chunks to enable parallel processing.
	var allChunks []encodeChunk
	for _, part := range parts {
		if part.isSpecial {
			allChunks = append(allChunks, part)
			continue
		}
		t.forEachPartChunk(part.text, func(c encodeChunk) {
			allChunks = append(allChunks, c)
		})
	}

	// Encode chunks. Use the parallel path only when the chunk count is
	// large enough to amortize goroutine/synchronization overhead.
	useParallel := true
	numWorkers := runtime.GOMAXPROCS(0)
	if numWorkers > len(allChunks) {
		numWorkers = len(allChunks)
	}
	if numWorkers < 2 || len(allChunks) < numWorkers*encodeParallelMinChunksPerWorker {
		useParallel = false
	}

	var ids []int32
	if !useParallel {
		for _, c := range allChunks {
			ids = t.appendEncodedChunk(ids, c)
		}
	} else {
		chunksPer := (len(allChunks) + numWorkers - 1) / numWorkers
		results := make([][]int32, numWorkers)
		var wg sync.WaitGroup

		for i := range numWorkers {
			start := i * chunksPer
			end := start + chunksPer
			if end > len(allChunks) {
				end = len(allChunks)
			}
			if start >= end {
				continue
			}

			wg.Add(1)
			go func(i int, chunks []encodeChunk) {
				defer wg.Done()
				var r []int32
				for _, c := range chunks {
					r = t.appendEncodedChunk(r, c)
				}
				results[i] = r
			}(i, allChunks[start:end])
		}
		wg.Wait()

		for _, r := range results {
			ids = append(ids, r...)
		}
	}

	if addBOS && t.vocab.BOS >= 0 {
		ids = append([]int32{t.vocab.BOS}, ids...)
	}
	return ids
}

// encodeChunkInto appends encoded tokens to ids and returns the extended slice.
// Uses BPE merge algorithm for both BPE and SentencePiece tokenization.
func (t *Tokenizer) encodeChunkInto(s string, ids []int32) []int32 {
	if s == "" {
		return ids
	}

	// Apply encoding transformation
	// SentencePiece: replace space with ▁
	// BPE: convert bytes using precomputed table (GPT-2 byte-level encoding)
	var encoded string
	if t.typ == TokenizerSentencePiece {
		encoded = strings.ReplaceAll(s, " ", "▁")
	} else {
		var sb strings.Builder
		sb.Grow(len(s) * 2)
		for i := range len(s) {
			sb.WriteRune(byteToRune[s[i]])
		}
		encoded = sb.String()
	}

	// A whole-vocabulary match can bypass ranked merges only when the model
	// requests it. Otherwise a higher-priority pair may split that same word.
	if t.ignoreMerges || utf8.RuneCountInString(encoded) == 1 {
		if id, ok := t.vocab.Reverse[encoded]; ok {
			return append(ids, id)
		}
	}

	return t.encodeBPEMerge(encoded, ids)
}
