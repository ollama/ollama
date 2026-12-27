package tokenizer

import (
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
)

const (
	encodeParallelMinInputBytes      = 4 * 1024
	encodeParallelMinChunksPerWorker = 128
	encodeBatchChunks                = 64 * 1024
)

type encodeChunk struct {
	text           string
	isSpecial      bool
	lstrip, rstrip bool // stripping may extend into an adjacent segment
}

type normalizerStep struct {
	kind   string
	prefix string
}

func (t *Tokenizer) normalize(s string) string {
	return t.normalizePart(s, true)
}

func (t *Tokenizer) normalizePart(s string, first bool) string {
	for _, step := range t.normalizers {
		switch step.kind {
		case "NFC":
			s = normalizeNFC(s)
		case "Prepend":
			if first && s != "" {
				s = step.prefix + s
			}
		case "Replace":
			if !t.inlineSpaces {
				s = strings.ReplaceAll(s, " ", "▁")
			}
		}
	}
	return s
}

func sentencePieceSpace(r rune) bool {
	return r == '▁' || r == '\n' || r == '\t'
}

// Every merge result is in the vocabulary. A pair of adjacent runes that
// never occurs inside a token can therefore never be joined, at any rank.
// Track only whitespace boundaries to keep this table small.
func (t *Tokenizer) recordSpaceJoins(token string) {
	var prev rune
	for i, r := range token {
		if i > 0 && sentencePieceSpace(r) {
			t.spaceJoins[[2]rune{prev, r}] = true
		}
		prev = r
	}
}

func (t *Tokenizer) forEachPartChunk(part string, fn func(encodeChunk)) {
	if len(t.pretokenizer) == 0 {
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
		if t.spaceJoins != nil && len(part) > 32 {
			// Keep whitespace runs and multi-word tokens intact. Independent
			// pieces use small merge heaps and can run on separate workers.
			start := 0
			var prev rune
			for i, r := range part {
				if r == ' ' {
					r = '▁'
				}
				if i > 0 && sentencePieceSpace(r) && !t.spaceJoins[[2]rune{prev, r}] {
					fn(encodeChunk{text: part[start:i]})
					start = i
				}
				prev = r
			}
			part = part[start:]
		}
		fn(encodeChunk{text: part})
		return
	}

	splitStages(t.pretokenizer, part, fn)
}

// Stream each split into the next stage instead of building a slice of
// every intermediate word, which can be as large as the input in digits.
func splitStages(stages []pretokenizer, text string, emit func(encodeChunk)) {
	if len(stages) == 1 {
		stages[0].split(text, func(s string) { emit(encodeChunk{text: s}) })
		return
	}
	stages[0].split(text, func(s string) { splitStages(stages[1:], s, emit) })
}

// Match literal added tokens before normalization and normalized ones
// before inserting any pretokenizer prefixes.
func (t *Tokenizer) forEachAddedToken(s string, literal bool, emit func(encodeChunk)) {
	for raw := range t.specialTokenMatcher.split(s, literal) {
		if !raw.isSpecial {
			raw.text = t.normalize(raw.text)
			if t.normalizedTokenMatcher.first != nil {
				for part := range t.normalizedTokenMatcher.split(raw.text, literal) {
					emit(part)
				}
				continue
			}
		}
		emit(raw)
	}
}

type encodeInput struct {
	text     string
	literal  bool
	segments []Segment
}

// Ordinary parts are normalized and never touch each other.
func (t *Tokenizer) forEachPart(input encodeInput, emit func(encodeChunk)) {
	emitPart := emit
	if input.literal {
		emitPart = func(part encodeChunk) {
			if part.isSpecial {
				// The added token matcher returns the dictionary spelling.
				part = encodeChunk{text: t.normalize(part.text)}
			}
			emit(part)
		}
	}
	if input.segments == nil {
		t.forEachAddedToken(input.text, input.literal, emitPart)
	} else {
		t.splitSegments(input.segments, false, emitPart)
	}
}

func (t *Tokenizer) forEachChunk(input encodeInput, emit func(encodeChunk)) {
	first := true
	t.forEachPart(input, func(part encodeChunk) {
		if part.isSpecial {
			emit(part)
		} else {
			text := part.text
			if t.typ == TokenizerSentencePiece && !t.normalizeSpaces {
				text = strings.ReplaceAll(text, " ", "▁")
			}
			if m := t.metaspace; m != nil && !strings.HasPrefix(text, "▁") {
				if m.PrependScheme == "always" || m.PrependScheme == "first" && first {
					text = "▁" + text
				}
			}
			t.forEachPartChunk(text, emit)
		}
		first = false
	})
}

func (t *encoder) appendEncodedChunk(ids []int32, c encodeChunk) []int32 {
	if c.isSpecial {
		if id, ok := t.specialTokens[c.text]; ok {
			return append(ids, id)
		}
		return ids
	}

	return t.encodeChunkInto(c.text, ids)
}

// Encode returns the token IDs for s, prepending BOS if requested and available.
// Concurrent calls are safe and each caller owns its result.
func (t *Tokenizer) Encode(s string, addBOS bool) []int32 {
	return t.encode(encodeInput{text: s}, addBOS)
}

func (t *Tokenizer) encode(input encodeInput, addBOS bool) []int32 {
	inputBytes := len(input.text)
	for _, seg := range input.segments {
		inputBytes += len(seg.Text)
	}
	if inputBytes >= encodeParallelMinInputBytes {
		// Avoid launching workers when concurrent requests already have
		// fewer than two CPUs each.
		active := activeEncodes.Add(1)
		defer activeEncodes.Add(-1)
		if n := runtime.GOMAXPROCS(0); int(active) <= n/2 {
			if ids, ok := t.encodeParallel(input, addBOS, n); ok {
				return ids
			}
		}
	}

	// Estimate three bytes per token when streaming directly into the result.
	ids := t.newIDs((inputBytes+2)/3, addBOS)
	if t.pieces != nil {
		ids = t.encodePieces(input, ids)
	} else {
		e := t.newEncoder()
		defer e.release()
		t.forEachChunk(input, func(c encodeChunk) { ids = e.appendEncodedChunk(ids, c) })
	}
	if len(ids) == 0 {
		return nil
	}
	return ids
}

func (t *Tokenizer) newIDs(n int, addBOS bool) []int32 {
	if addBOS && t.vocab.BOS >= 0 {
		ids := make([]int32, 1, n+1)
		ids[0] = t.vocab.BOS
		return ids
	}
	if n == 0 {
		return nil
	}
	return make([]int32, 0, n)
}

var activeEncodes atomic.Int32

// One request owns the workspace until every worker has finished. Workers take
// batches of chunks until none are left, and results stay in input order.
type parallelEncode struct {
	tok     *Tokenizer
	chunks  []encodeChunk
	spans   bool // chunks are text that workers still have to split
	raw     bool // spans can contain added tokens
	next    atomic.Int32
	results [][]int32 // of each batch
	work    func()    // reused, so starting a worker doesn't allocate
	wg      sync.WaitGroup
}

var parallelEncodes = sync.Pool{New: func() any {
	p := new(parallelEncode)
	p.work = func() {
		p.encode()
		p.wg.Done()
	}
	return p
}}

// encodeParallel returns false if there is no safe place to cut the text.
func (t *Tokenizer) encodeParallel(input encodeInput, addBOS bool, workers int) ([]int32, bool) {
	p := parallelEncodes.Get().(*parallelEncode)
	defer p.release()
	p.tok, p.spans = t, t.pieces != nil
	ids := t.newIDs(0, addBOS)
	if p.spans {
		if !p.splitInput(input, workers) {
			return nil, false
		}
		n := len(p.chunks)
		return p.run(ids, n, min(workers, max(2, n/4))), true
	}
	flush := func() {
		batches := max(1, min(4*workers, len(p.chunks)/encodeParallelMinChunksPerWorker))
		ids = p.run(ids, batches, min(workers, batches))
	}
	t.forEachChunk(input, func(c encodeChunk) {
		// Bound temporary storage even if every byte is a separate token.
		if len(p.chunks) == encodeBatchChunks {
			flush()
		}
		p.chunks = append(p.chunks, c)
	})
	flush()
	return ids, true
}

func (p *parallelEncode) run(ids []int32, batches, workers int) []int32 {
	p.next.Store(0)
	p.results = slices.Grow(p.results[:0], batches)[:batches]
	p.wg.Add(workers)
	for range workers - 1 {
		go p.work()
	}
	p.work()
	p.wg.Wait()

	total := 0
	for _, r := range p.results {
		total += len(r)
	}
	ids = slices.Grow(ids, total)
	for _, r := range p.results {
		ids = append(ids, r...)
	}
	clear(p.chunks)
	p.chunks = p.chunks[:0]
	return ids
}

func (p *parallelEncode) encode() {
	e := p.tok.newEncoder()
	defer e.release()
	n := len(p.results)
	for i := int(p.next.Add(1)) - 1; i < n; i = int(p.next.Add(1)) - 1 {
		ids := p.results[i][:0]
		for _, c := range p.chunks[i*len(p.chunks)/n : (i+1)*len(p.chunks)/n] {
			switch {
			case c.isSpecial || !p.spans:
				ids = e.appendEncodedChunk(ids, c)
			case p.raw:
				ids = p.tok.encodePieces(encodeInput{text: c.text}, slices.Grow(ids, len(c.text)/3))
			default:
				ids = e.words(c.text, slices.Grow(ids, len(c.text)/3))
			}
		}
		p.results[i] = ids
	}
}

func (p *parallelEncode) release() {
	// Avoid retaining an unusually large request or keeping prompt strings
	// and tokenizer vocabularies alive between calls.
	var size int
	for _, ids := range p.results[:cap(p.results)] {
		size += cap(ids)
	}
	if size > 256*1024 {
		return
	}
	p.tok = nil
	parallelEncodes.Put(p)
}

func (t *encoder) encodeChunkInto(s string, ids []int32) []int32 {
	if s == "" {
		return ids
	}
	// A whole-vocabulary match can bypass ranked merges only when the model
	// requests it. Otherwise a higher-priority pair may split that same word.
	if t.ignoreMerges && len(s) <= t.maxTokenBytes {
		if id, ok := t.vocab.Reverse[s]; ok {
			return append(ids, id)
		}
	}
	return t.encodeBPEMerge(s, ids)
}
