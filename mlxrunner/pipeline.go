package mlxrunner

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/tokenizer"
)

func prefillChunkSize() int {
	return 2 << 10
}

// prefillPlan holds the absolute batch ends for models that are sensitive to
// prefill width. Compute it from the prompt before looking at cached state.
type prefillPlan []int

func planPrefill(length int, items []mediaItem) prefillPlan {
	end := length - 1 // leave the decode seed
	offsets := prefillSnapshotOffsets(length)
	for i, offset := range offsets {
		offsets[i] = prefillSnapshotOffset(items, offset, 0)
	}
	slices.Sort(offsets)

	var plan prefillPlan
	for pos := 0; pos < end; {
		n := min(prefillChunkSize(), end-pos)
		for len(offsets) > 0 && offsets[0] <= pos {
			offsets = offsets[1:]
		}
		if len(offsets) > 0 {
			n = min(n, offsets[0]-pos)
		}
		pos += extendMediaChunk(items, pos, n, end)
		plan = append(plan, pos)
	}
	return plan
}

// restoreOffset rounds down to a completed batch. An empty plan lets models
// with width-independent prefill reuse arbitrary prefix lengths.
func (p prefillPlan) restoreOffset(offset int) int {
	if len(p) == 0 {
		return offset
	}
	i, exact := slices.BinarySearch(p, offset)
	if exact {
		return offset
	}
	if i == 0 {
		return 0
	}
	return p[i-1]
}

func prefillSnapshotOffsets(length int) []int {
	var offsets []int
	for offset := prefillSnapshotInterval; offset < length; offset += prefillSnapshotInterval {
		offsets = append(offsets, offset)
	}
	const preThinking = 4
	if end := length - preThinking; end > 0 {
		offsets = append(offsets, end)
	}
	return offsets
}

const maxTurnStartSnapshots = 4

// turnStartTokens returns the special token IDs that mark the start of a chat
// turn for the given tokenizer.
func turnStartTokens(tok *tokenizer.Tokenizer) []int32 {
	if tok == nil {
		return nil
	}
	var ids []int32
	for _, marker := range []string{"<|im_start|>", "<|start_header_id|>", "<start_of_turn>"} {
		if id, ok := tok.GetSpecialToken(marker); ok {
			ids = append(ids, id)
		}
	}
	return ids
}

// lastTurnStartOffsets returns up to limit token offsets where a turn-start
// token appears, excluding offset 0, in ascending order.
func lastTurnStartOffsets(tokens, turnStarts []int32, limit int) []int {
	if len(turnStarts) == 0 || limit <= 0 {
		return nil
	}
	var offsets []int
	for i := len(tokens) - 1; i > 0 && len(offsets) < limit; i-- {
		if slices.Contains(turnStarts, tokens[i]) {
			offsets = append(offsets, i)
		}
	}
	slices.Reverse(offsets)
	return offsets
}

// A longer prompt can reuse states at unchanged prefill widths. Keep the
// last full batch in addition to the usual periodic and terminal captures,
// plus the start of the last few chat turns so edits to the previous turn do
// not fall back to the last periodic snapshot.
func (s *cacheSession) scheduleGenerationSnapshots() {
	offsets := prefillSnapshotOffsets(len(s.inputs))
	if s.cache != nil {
		offsets = append(offsets, lastTurnStartOffsets(s.inputs, s.cache.turnStartTokens, maxTurnStartSnapshots)...)
	}
	for i := len(s.prefill) - 1; i >= 0; i-- {
		start := 0
		if i > 0 {
			start = s.prefill[i-1]
		}
		if end := s.prefill[i]; end-start == prefillChunkSize() {
			offsets = append(offsets, end)
			break
		}
	}
	s.schedulePrefillSnapshots(offsets)
}

// Prepare tokenizes the prompt and validates it against the model's
// context length. It is safe to call from any goroutine. On success it
// populates request.Tokens and adjusts request.Options.NumPredict.
func (r *Runner) Prepare(request *request) (err error) {
	if r.Model == nil {
		return errors.New("model not loaded")
	}
	if request.JSONDocument {
		if _, ok := r.Model.(model.GroundingModel); !ok {
			return errors.New("model does not support grounding document output")
		}
		if request.Logprobs {
			return errors.New("document output does not support logprobs")
		}
	}

	// Launched first so the compile overlaps tokenization and media
	// preparation as well as prefill.
	grammar, err := r.grammarEngine.prepare(request.Format, request.ToolGrammar)
	if err != nil {
		return err
	}
	request.Grammar = grammar
	defer func() {
		if err != nil {
			request.Grammar.close()
			request.Grammar = nil
		}
	}()

	for _, seg := range request.Segments {
		for _, id := range seg.Tokens {
			if id < 0 || id >= r.Tokenizer.VocabSize() {
				return fmt.Errorf("invalid prompt token %d", id)
			}
		}
	}

	var tokens []int32
	var items []mediaItem
	prompt := newPromptText(request.Prompt, request.Segments)
	if len(request.Media) == 0 {
		tokens = prompt.encode(r.Tokenizer, 0, len(request.Prompt), r.Tokenizer.AddBOS())
	} else {
		mm, ok := r.Model.(model.MediaModel)
		if !ok {
			kind := string(request.Media[0].Kind)
			if kind == "" {
				kind = "media"
			}
			return fmt.Errorf("this model does not support %s input", kind)
		}
		prepared, bound, err := r.expandMedia(mm, prompt, request.Media)
		if err != nil {
			return err
		}
		tokens, items = prepared.Tokens, bound
		request.Layout = prepared.Layout
	}

	if validator, ok := r.Model.(model.PromptTokenValidator); ok {
		for _, token := range tokens {
			if err := validator.ValidatePromptToken(token); err != nil {
				return err
			}
		}
	}

	if len(tokens) == 0 {
		return errors.New("empty prompt")
	}

	if len(tokens) >= r.contextLength {
		return model.PromptTooLong(len(tokens), r.contextLength)
	}

	// Cap generation to stay within the model's context length
	maxGenerate := r.contextLength - len(tokens)
	if request.Options.NumPredict <= 0 {
		request.Options.NumPredict = maxGenerate
	} else {
		request.Options.NumPredict = min(request.Options.NumPredict, maxGenerate)
	}

	request.Tokens = tokens
	request.MediaItems = items
	return nil
}

// The initial cache and draft state use slot zero.
const pipelineSlot = 0

// skipCleanupOnPanic keeps a backend failure from being replaced by cleanup
// that evaluates or saves partially updated cache state.
func skipCleanupOnPanic(cleanup func()) {
	if failure := recover(); failure != nil {
		panic(failure)
	}
	cleanup()
}

// prefillCursor advances one prompt chunk at a time so decoding can run between
// chunks.
type prefillCursor struct {
	r                   *Runner
	session             *cacheSession
	spec                *speculationSession
	media               *requestMedia
	grounding           model.GroundingState
	processed, position int
	started             time.Time
}

func (r *Runner) newPrefill(session *cacheSession, spec *speculationSession, media *requestMedia) *prefillCursor {
	p := &prefillCursor{
		r: r, session: session, spec: spec, media: media,
		position: len(session.inputs) - len(session.remaining), started: time.Now(),
	}
	// Request periodic snapshots during prefill and near the end of the
	// prompt so that long prompts can be partially restored and
	// thinking/generation can be retried without full reprocessing.
	session.scheduleGenerationSnapshots()
	// Free restored items' buffers now: on a full cache hit the loop never runs.
	media.free(p.position)
	return p
}

// chunkRows returns the row count of the chunk at absolute position, the
// extent the step loop processes it in; zero once the plan has ended.
func (p *prefillCursor) chunkRows(position int) int {
	if plan := p.session.prefill; len(plan) > 0 {
		i, atEnd := slices.BinarySearch(plan, position)
		if atEnd {
			i++
		}
		if i == len(plan) {
			return 0
		}
		return plan[i] - position
	}
	end := len(p.session.inputs) - 1
	return p.media.extendChunk(position, min(prefillChunkSize(), end-position), end)
}

// prefetchPLE pre-stages the n-gram embedding rows the chunk after this step's
// will read: the stage starts once this step's forward has consumed its own
// stage, and the next chunk's PLE layer adopts it instead of staging inline.
func (p *prefillCursor) prefetchPLE(tokens []int32, n int) {
	prefetcher, ok := p.r.Model.(model.PLEPrefetcher)
	if !ok {
		return
	}
	position := p.processed + n
	next := p.chunkRows(p.position + n)
	if next <= 0 || position+next > len(tokens) {
		return
	}
	prefetcher.PrefetchPLE(tokens[:position], tokens[position:position+next])
}

func (p *prefillCursor) step(ctx context.Context) (bool, error) {
	tokens := p.session.remaining
	if err := ctx.Err(); err != nil {
		// Settle the drafter with the next prompt token so the caches
		// rest level with the recorded keys and a retry resumes exactly
		// where this prefill stopped.
		p.spec.settle(mlx.FromValues(tokens[p.processed:p.processed+1], 1))
		return false, err
	}
	if len(tokens)-p.processed <= 1 {
		return true, nil
	}
	n := p.chunkRows(p.position)
	var captureErr error
	mlx.Scoped(func() {
		chunkIDs := mlx.FromValues(tokens[p.processed:p.processed+n], 1, n)
		chunkMedia := p.media.batchMedia(p.position, n)
		b := &batch.Batch{
			InputIDs:     chunkIDs,
			SeqOffsets:   []int32{int32(p.position)},
			SeqQueryLens: []int32{int32(n)},
			Media:        chunkMedia,
			Layout:       p.media.rowLayout(),
		}
		forward := mlx.ScopedArrays(func() []*mlx.Array {
			hidden, auxHidden := p.r.Model.Forward(b, cache.Layers(p.session.caches))
			if p.grounding != nil {
				return []*mlx.Array{auxHidden, hidden}
			}
			return []*mlx.Array{auxHidden}
		})
		// Start the next chunk's PLE row reads here, not after the eval, so they
		// overlap this chunk's GPU work instead of stalling the next forward.
		p.prefetchPLE(tokens, n)
		var state []*mlx.Array
		for _, c := range p.session.caches {
			if c != nil {
				state = append(state, c.State()...)
			}
		}
		mlx.Eval(state...)
		// Report to the drafter only after the chunk's eval: a draft
		// flush evaluates.
		p.spec.committed(chunkIDs, forward[0], p.position, chunkMedia)
		if p.grounding != nil {
			// Combining images releases their individual feature handles. The
			// drafter must borrow its own handles before that ownership change.
			captureErr = p.grounding.CapturePrefill(b, forward[1])
		}
		// Freed after committed so the drafter can capture rows its
		// deferred flush still embeds.
		p.media.free(p.position + n)
	})
	p.processed += n
	p.position += n
	if captureErr != nil {
		return false, captureErr
	}
	slog.Info("Prompt processing progress", "processed", p.processed, "total", len(tokens))
	logutil.TraceContext(ctx, "mlx prompt forward", "processed", p.processed, "total", len(tokens), "tokens", n, "memory", mlx.Memory{})
	mlx.ClearCache()
	return len(tokens)-p.processed <= 1, nil
}

func (p *prefillCursor) seed() *mlx.Array {
	// Settle before attaching: snapshots attach only at offsets every cache
	// has crossed, and the draft caches stay a pair short of the target
	// until the seed completes the frontier pair.
	seed := mlx.FromValues(p.session.remaining[p.processed:], 1)
	p.spec.settle(seed)
	p.session.attachPrefillSnapshots()
	return seed
}

// A decoder produces each run of tokens to emit, owning its own dispatch and
// synchronization; the decode loop owns the budget, emission, and
// cancellation. next may return none while its first tokens are in flight.
type decoder interface {
	next(remaining int) ([]sampler.Result, error)

	// drain ends production, returning any results sampled but never
	// delivered through next and the position the next forward would have
	// taken, and surfaces the decoder's deferred fault; the decoder remains
	// closeable.
	drain() ([]sampler.Result, int, error)

	close()
}

type generationOutput struct {
	r                *Runner
	session          *cacheSession
	detok            detokenizer
	limit, generated int
	started          time.Time
	final            CompletionResponse
	document         bool
}

func newGenerationOutput(r *Runner, request request, session *cacheSession, promptEval time.Duration) *generationOutput {
	cached := len(session.inputs) - len(session.remaining)
	return &generationOutput{
		r: r, session: session, limit: request.Options.NumPredict, started: time.Now(),
		document: request.JSONDocument,
		detok:    detokenizer{tokenizer: r.Tokenizer, stops: request.Options.Stop, wantLogprobs: request.SamplerOpts.Logprobs, wantTopLogprobs: request.SamplerOpts.TopLogprobs},
		final:    CompletionResponse{Done: true, DoneReason: 1, PromptEvalCount: len(request.Tokens), PromptEvalCachedCount: &cached, PromptEvalDuration: promptEval},
	}
}

func (o *generationOutput) consume(results []sampler.Result) ([]CompletionResponse, bool) {
	var responses []CompletionResponse
	done := false
	for _, res := range results {
		id := res.Token.Int()
		// Record all produced tokens, including speculative overshoot.
		o.session.outputs = append(o.session.outputs, id)
		if done {
			continue
		}
		if o.r.Tokenizer.IsEOS(id) {
			o.final.DoneReason = 0
			done = true
			continue
		}
		o.generated++
		done = o.generated >= o.limit
		if o.document {
			// The document is built from the token ids when generation ends.
			continue
		}
		response, stopped := o.detok.detokenize(res)
		if response.Content != "" {
			responses = append(responses, response)
		}
		if stopped {
			o.final.DoneReason = 0
			done = true
		}
	}
	if done {
		if out := o.detok.flush(); out.Content != "" {
			responses = append(responses, out)
		}
	}
	return responses, done
}

func (o *generationOutput) finish() CompletionResponse {
	o.final.EvalCount = o.generated
	o.final.EvalDuration = time.Since(o.started)
	return o.final
}

// pipelinedDecoder decodes one token per row per call, one call ahead of
// emission: the forward for the next tokens is dispatched before the
// returned ones are synchronized, so the device runs ahead of host
// emission. While no grammar constrains, the next sample is fused onto the
// forward's chain. A constraining grammar's sample needs a token mask that
// depends on the returned token's value, so only the forward runs ahead
// and the host's grammar work overlaps it.
type pipelinedDecoder struct {
	r      *Runner
	slotID int
	// spec, when non-nil, receives every forwarded token and settles its
	// drafter at close, keeping a non-drafting session's draft KV level.
	spec     *speculationSession
	caches   []cache.Cache
	layout   []any      // the request's per-row layout state, stamped on every forward
	grammars []*grammar // row i's grammar; nil rows are unconstrained
	position int
	pending  sampler.Result // in flight: sampled, not yet forwarded
	scope    *mlx.Scope     // holds pending across steps
	// Steps run ahead asynchronously: when one faults, its token is already
	// forwarded and still has to be returned, so err waits for the next call.
	err error
}

func (r *Runner) pipelinedDecoder(slotID int, spec *speculationSession, caches []cache.Cache, seed *mlx.Array, position int, layout []any, g *grammar) *pipelinedDecoder {
	t := &pipelinedDecoder{
		r: r, slotID: slotID, spec: spec, caches: caches, layout: layout, position: position,
		grammars: []*grammar{g}, scope: mlx.NewScope(),
	}
	logits := t.constrain(t.forward(seed), nil)
	t.pending = t.sample(logits)
	return t
}

// constrain overlaps the forward with host grammar work. A failure belongs to
// the next sample: the previous token has already been forwarded and is still
// returned to the caller.
func (t *pipelinedDecoder) constrain(logits, previous *mlx.Array) *mlx.Array {
	if !t.r.grammarEngine.hasGrammar(t.grammars) {
		return logits
	}
	mlx.AsyncEval(logits)
	var err error
	if previous != nil {
		err = t.failRows(t.r.grammarEngine.accept(t.grammars, previous.Ints()))
	}
	logits, errs := t.r.grammarEngine.mask(t.grammars, logits, nil)
	t.err = errors.Join(err, t.failRows(errs))
	return logits
}

// failRows clears the grammars of rows whose grammar work faulted — a dead
// row does no further grammar work — and joins their errors.
func (t *pipelinedDecoder) failRows(errs []error) error {
	for i, err := range errs {
		if err != nil {
			t.grammars[i] = nil
		}
	}
	return errors.Join(errs...)
}

func (t *pipelinedDecoder) next(int) ([]sampler.Result, error) {
	if t.err != nil {
		return nil, t.err
	}
	out := t.pending
	logits := t.constrain(t.forward(out.Token.ExpandDims(-1)), out.Token)

	t.pending = t.sample(logits)

	t.scope.Detach(out.Arrays()...)
	return []sampler.Result{out}, nil
}

// forward runs the model one step over token, shaped [B, L], and returns the
// final position's [B, 1, V] logits, still lazy.
func (t *pipelinedDecoder) forward(token *mlx.Array) *mlx.Array {
	return mlx.ScopedArrays(func() []*mlx.Array {
		hidden, auxHidden := t.r.Model.Forward(&batch.Batch{
			InputIDs:     token,
			SeqOffsets:   []int32{int32(t.position)},
			SeqQueryLens: []int32{int32(token.Dim(1))},
			Layout:       t.layout,
		}, cache.Layers(t.caches))
		t.spec.committed(token, auxHidden, t.position, nil)
		t.position += token.Dim(1)
		logits := t.r.shortListUnembed(hidden, t.r.grammarEngine.hasGrammar(t.grammars), t.slotID)
		return []*mlx.Array{logits.Slice(mlx.Slice(), mlx.Slice(logits.Dim(1)-1), mlx.Slice())}
	})[0]
}

// sample dispatches the batched sample over the decoder's rows. On an
// unconstrained step it fuses onto the forward's chain, so the whole step
// is in flight before the previous tokens are synchronized.
func (t *pipelinedDecoder) sample(logits *mlx.Array) sampler.Result {
	next := t.r.Sampler.Sample([]int{t.slotID}, logits.Squeeze(1))
	mlx.Scoped(func() {
		arrays := next.Arrays()
		for _, layer := range t.caches {
			if layer != nil {
				arrays = append(arrays, layer.State()...)
			}
		}
		// Evaluate persistent cache roots alongside the sample, as in
		// batched decoding. Some models do not consume every cache root
		// through their logits graph.
		mlx.AsyncEval(arrays...)
	})
	t.scope.Attach(next.Arrays()...)
	return next
}

// drain ends production: it returns the in-flight sample (sampled but never
// forwarded) and the position its forward would have taken, surfacing the
// decoder's deferred fault. The decoder keeps the sample for close.
func (t *pipelinedDecoder) drain() ([]sampler.Result, int, error) {
	err := t.err
	if err == nil && t.r.grammarEngine.hasGrammar(t.grammars) {
		// The sample leaves without its forward, so its accept runs here.
		err = t.failRows(t.r.grammarEngine.accept(t.grammars, t.pending.Token.Ints()))
	}
	if err == nil {
		t.scope.Detach(t.pending.Arrays()...)
	}
	return []sampler.Result{t.pending}, t.position, err
}

func (t *pipelinedDecoder) close() {
	// The in-flight sample's forward was never dispatched; its report settles
	// the drafter level with the caches' resting offset.
	t.spec.settle(t.pending.Token)
	t.scope.Close()
}

// detokenizer turns sampled tokens into response text. It holds back the
// bytes of an unfinished UTF-8 character and any text that could be the
// start of a stop string. A held token's logprob goes out with the chunk
// that carries the token's first byte.
type detokenizer struct {
	tokenizer       *tokenizer.Tokenizer
	stops           []string
	wantLogprobs    bool
	wantTopLogprobs int

	held     bytes.Buffer  // decoded text not yet sent
	logprobs []llm.Logprob // logprobs of the tokens in held
	starts   []int         // where each of those tokens begins in held
}

// clampLogprobs floors logprobs at -9999, the OpenAI-compatible bound;
// tokens a grammar masked out would otherwise report -Inf, which JSON
// cannot encode.
func clampLogprobs(logprobs []llm.Logprob) {
	for i := range logprobs {
		logprobs[i].Logprob = max(logprobs[i].Logprob, -9999)
		for j := range logprobs[i].TopLogprobs {
			logprobs[i].TopLogprobs[j].Logprob = max(logprobs[i].TopLogprobs[j].Logprob, -9999)
		}
	}
}

// detokenize adds a token and returns the text that is now safe to send. It
// reports whether a stop string completed; the stop and anything after it
// are dropped.
func (d *detokenizer) detokenize(res sampler.Result) (CompletionResponse, bool) {
	logprobs := buildLogprob(res, d.wantLogprobs, d.wantTopLogprobs, d.tokenizer.Decode)
	clampLogprobs(logprobs)
	for range logprobs {
		d.starts = append(d.starts, d.held.Len())
	}
	d.logprobs = append(d.logprobs, logprobs...)
	d.held.WriteString(d.tokenizer.Decode([]int32{res.Token.Int()}))

	held := d.held.Bytes()
	text := string(held[:validUTF8PrefixLen(held)])
	if i := indexStop(text, d.stops); i >= 0 {
		resp := d.take(i)
		d.held.Reset()
		d.logprobs, d.starts = nil, nil
		return resp, true
	}
	return d.take(len(text) - partialStopLen(text, d.stops)), false
}

// flush returns the complete text still held when generation ends.
func (d *detokenizer) flush() CompletionResponse {
	return d.take(validUTF8PrefixLen(d.held.Bytes()))
}

// take removes the first n held bytes and returns them with the logprobs of
// the tokens that begin in them.
func (d *detokenizer) take(n int) CompletionResponse {
	resp := CompletionResponse{Content: string(d.held.Next(n))}
	// starts is ascending, so k counts the tokens that begin before n.
	k, _ := slices.BinarySearch(d.starts, n)
	if k > 0 {
		resp.Logprobs = d.logprobs[:k:k]
	}
	d.logprobs, d.starts = d.logprobs[k:], d.starts[k:]
	for i := range d.starts {
		d.starts[i] -= n
	}
	return resp
}

// indexStop returns the byte offset of the earliest stop string in text, or -1.
func indexStop(text string, stops []string) int {
	first := -1
	for _, s := range stops {
		if s == "" {
			continue
		}
		if i := strings.Index(text, s); i >= 0 && (first < 0 || i < first) {
			first = i
		}
	}
	return first
}

// partialStopLen returns the length of the longest suffix of text that is a
// proper prefix of a stop string.
func partialStopLen(text string, stops []string) int {
	longest := 0
	for _, s := range stops {
		for n := min(len(text), len(s)-1); n > longest; n-- {
			if strings.HasPrefix(s, text[len(text)-n:]) {
				longest = n
				break
			}
		}
	}
	return longest
}

// buildLogprob converts the sampler's logprob tensors into the wire-format
// llm.Logprob entries the caller wants. The sampler populates its logprob
// tensors whenever any registered slot requested them, so the caller must
// gate emission on its own request config (wantLogprobs / wantTopLogprobs)
// rather than on whether the tensors happen to be non-nil.
func buildLogprob(sample sampler.Result, wantLogprobs bool, wantTopLogprobs int, decode func([]int32) string) []llm.Logprob {
	if !wantLogprobs || sample.Logprob == nil {
		return nil
	}
	tok := func(id int32) string { return decode([]int32{id}) }

	out := llm.Logprob{
		TokenLogprob: llm.TokenLogprob{
			Token:   tok(sample.Token.Int()),
			Logprob: float64(sample.Logprob.Floats()[0]),
		},
	}

	if wantTopLogprobs > 0 && sample.TopTokens != nil {
		ids := sample.TopTokens.Ints()
		vals := sample.TopLogprobs.Floats()
		pairs := make([]llm.TokenLogprob, len(ids))
		for i, id := range ids {
			pairs[i] = llm.TokenLogprob{
				Token:   tok(id),
				Logprob: float64(vals[i]),
			}
		}
		// The sampler emits the top maxK across registered slots via
		// Argpartition, which leaves entries unsorted.
		sort.Slice(pairs, func(i, j int) bool {
			return pairs[i].Logprob > pairs[j].Logprob
		})
		if wantTopLogprobs < len(pairs) {
			pairs = pairs[:wantTopLogprobs]
		}
		out.TopLogprobs = pairs
	}
	return []llm.Logprob{out}
}
