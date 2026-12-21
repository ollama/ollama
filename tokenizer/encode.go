package tokenizer

import (
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

const (
	encodeParallelMinInputBytes      = 4 * 1024
	encodeParallelMinChunksPerWorker = 128
	encodeBatchChunks                = 64 * 1024
)

type encodeChunk struct {
	text      string
	isSpecial bool
}

func (t *Tokenizer) normalize(s string) string {
	if t.normalizeNFC {
		s = normalizeNFC(s)
	}
	if t.normalizeSpaces {
		s = strings.ReplaceAll(s, " ", "▁")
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
		if !raw.isSpecial && !t.inlineSpaces {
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

func (t *Tokenizer) forEachChunk(input encodeInput, emit func(encodeChunk)) {
	first := true
	emitPart := func(part encodeChunk) {
		if part.isSpecial && !input.literal {
			emit(part)
		} else {
			text := part.text
			if part.isSpecial {
				// The added token matcher returns the dictionary spelling.
				text = t.normalize(text)
			}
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
	}

	if input.segments == nil {
		t.forEachAddedToken(input.text, input.literal, emitPart)
	} else {
		t.forEachSegmentPart(input.segments, emitPart)
	}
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
	usePieces := t.pieces != nil && !input.literal && input.segments == nil && inputBytes >= encodeParallelMinInputBytes
	if inputBytes >= encodeParallelMinInputBytes {
		if usePieces {
			t.pieces.once.Do(t.pieces.init)
		}
		// Avoid launching workers when concurrent requests already have
		// fewer than two CPUs each.
		active := activeEncodes.Add(1)
		defer activeEncodes.Add(-1)
		if n := runtime.GOMAXPROCS(0); int(active) <= n/2 {
			return t.encodeParallel(input, inputBytes, addBOS, n, usePieces)
		}
	}

	// Estimate three bytes per token when streaming directly into the result.
	ids := t.newIDs((inputBytes+2)/3, addBOS)
	if usePieces {
		ids = t.encodeText(input.text, ids)
	} else {
		e := encoder{Tokenizer: t}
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

// One request owns the workspace until every worker has finished. Cache the
// worker functions so launching a batch doesn't allocate a closure per worker.
type parallelEncode struct {
	next    atomic.Int32
	whole   bool // chunks are independent text spans, including added tokens
	tok     *Tokenizer
	chunks  []encodeChunk
	results [][]int32
	tasks   []func()
	wg      sync.WaitGroup
}

var parallelEncodes = sync.Pool{New: func() any { return new(parallelEncode) }}

func (t *Tokenizer) encodeParallel(input encodeInput, inputBytes int, addBOS bool, workers int, usePieces bool) []int32 {
	p := parallelEncodes.Get().(*parallelEncode)
	p.tok = t
	var ids []int32
	flush := func(more bool) {
		total := p.run(workers)
		if ids == nil {
			if more {
				// Use the first full batch to estimate output density. For
				// example, a run of digits can produce one ID per byte.
				var bytes int
				for _, c := range p.chunks {
					bytes += len(c.text)
				}
				if remaining := inputBytes - bytes; bytes > 0 && remaining > 0 {
					// Leave room for a denser tail without estimating
					// more than one token per remaining input byte.
					estimate := int(float64(remaining) * float64(total) / float64(bytes))
					total += min(remaining, estimate+estimate/8)
				}
			}
			ids = t.newIDs(total, addBOS)
		} else {
			ids = slices.Grow(ids, total)
		}
		for _, r := range p.results {
			ids = append(ids, r...)
		}
		clear(p.chunks)
		p.chunks = p.chunks[:0]
	}

	p.whole = usePieces && p.splitText(input.text, workers)
	if !p.whole {
		t.forEachChunk(input, func(c encodeChunk) {
			// Bound temporary storage even if every byte is a separate token.
			if len(p.chunks) == encodeBatchChunks {
				flush(true)
			}
			if len(p.chunks) == encodeParallelMinChunksPerWorker {
				p.chunks = slices.Grow(p.chunks, min(inputBytes/4, encodeBatchChunks-len(p.chunks)))
			}
			p.chunks = append(p.chunks, c)
		})
	}
	flush(false)
	p.release()
	if len(ids) == 0 {
		return nil
	}
	return ids
}

func (p *parallelEncode) run(workers int) int {
	var n int
	if p.whole {
		// A worker that finishes early can take the next span. The output
		// stays in input order regardless of the order workers finish.
		p.next.Store(0)
		n = len(p.chunks)
		workers = min(workers, max(2, n/4))
	} else {
		workers = max(1, min(workers, len(p.chunks)/encodeParallelMinChunksPerWorker))
		n = workers
	}
	p.results = slices.Grow(p.results[:0], n)[:n]
	for len(p.tasks) < workers-1 {
		i := len(p.tasks)
		p.tasks = append(p.tasks, func() {
			p.encode(i)
			p.wg.Done()
		})
	}
	p.wg.Add(workers - 1)
	for _, task := range p.tasks[:workers-1] {
		go task()
	}
	p.encode(workers - 1)
	p.wg.Wait()

	total := 0
	for _, r := range p.results {
		total += len(r)
	}
	return total
}

func (p *parallelEncode) encode(i int) {
	if p.whole {
		for {
			j := int(p.next.Add(1)) - 1
			if j >= len(p.chunks) {
				return
			}
			s := p.chunks[j].text
			ids := slices.Grow(p.results[j][:0], len(s)/3)
			p.results[j] = p.tok.encodeText(s, ids)
		}
	}
	n := len(p.results)
	batch := p.chunks[i*len(p.chunks)/n : (i+1)*len(p.chunks)/n]
	ids := slices.Grow(p.results[i][:0], len(batch))
	p.results[i] = p.tok.encodeBatch(ids, batch)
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

func (t *Tokenizer) encodeBatch(ids []int32, chunks []encodeChunk) []int32 {
	e := encoder{Tokenizer: t}
	for _, c := range chunks {
		ids = e.appendEncodedChunk(ids, c)
	}
	return ids
}

func (t *encoder) encodeChunkInto(s string, ids []int32) []int32 {
	if s == "" {
		return ids
	}
	// A whole-vocabulary match can bypass ranked merges only when the model
	// requests it. Otherwise a higher-priority pair may split that same word.
	// The byte alphabet can only expand the input. Skip conversion for runs
	// longer than the longest vocabulary spelling.
	if t.ignoreMerges && len(s) <= t.maxTokenBytes {
		var id int32
		var ok bool
		if t.typ == TokenizerBPE {
			// Map lookups can use string(buf) without copying the bytes.
			buf := make([]byte, 0, 64)
			if len(s) > cap(buf)/2 {
				buf = make([]byte, 0, 2*len(s))
			}
			for i := range len(s) {
				r := byteToRune[s[i]]
				if r < utf8.RuneSelf {
					buf = append(buf, byte(r))
				} else {
					buf = utf8.AppendRune(buf, r)
				}
			}
			id, ok = t.vocab.Reverse[string(buf)]
		} else {
			id, ok = t.vocab.Reverse[s]
		}
		if ok {
			return append(ids, id)
		}
	}
	if t.pieces != nil && len(s) > 1 && len(s) <= smallMergeLimit && asciiString(s) {
		return t.smallMerge(s, ids)
	}
	return t.encodeBPEMerge(s, ids)
}
