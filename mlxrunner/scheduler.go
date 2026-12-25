package mlxrunner

import (
	"context"
	"fmt"
	"log/slog"
	"slices"
	"time"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// snapshotAlignedPrefill keeps prefill batch widths consistent across restores.
type snapshotAlignedPrefill interface {
	AlignPrefillToSnapshots()
}

type batchSlot struct {
	adapter     *adapterView
	id          int
	cache       *prefixCache
	targets     []cache.Cache
	speculation *speculation
	request     *batchRequest
	evaluation  *activeEvaluation
	speech      *speechRequest
	scoreCache  *prefixCache
	scoreHidden *cache.HiddenCache
}

func (slot *batchSlot) busy() bool {
	return slot.request != nil || slot.evaluation != nil || slot.speech != nil
}

// activeCache identifies state still owned by an executing session. A response
// waiting for a slow reader no longer needs the completed session's cache.
func (slot *batchSlot) activeCache() *prefixCache {
	if slot.request != nil && !slot.request.finished {
		return slot.cache
	}
	if slot.evaluation != nil {
		return slot.scoreCache
	}
	return nil
}

type batchRequest struct {
	request   request
	session   *cacheSession
	media     *requestMedia
	spec      *speculationSession
	prefill   *prefillCursor
	decoder   decoder
	grammar   *grammar
	output    *generationOutput
	grounding model.GroundingState
	responses []CompletionResponse
	finished  bool
	restore   *checkpointRestore

	// Captured before waiting for grammar compilation.
	promptEval time.Duration
}

type batchScheduler struct {
	r                 *Runner
	slots             []*batchSlot
	nextPrefill       int
	keepScratch       bool
	drafting          batchDrafting
	snapshotWorkspace int64
	snapshotTimer     *time.Timer
	memory            memoryObserver

	// Half of MLX's resource limit, or -1 if there is none. Zero until read.
	arrayLimit int

	// pending holds the speculative groups proposed at the last decode tick.
	// Their drafts run on the GPU across the tick boundary; the next tick
	// verifies them first, then proposes the following round, and only then
	// emits: the accept's host work lands under the newly proposed drafts
	// instead of idling the GPU between rounds.
	pending []specGroup
}

// specGroup is one tick's filed speculative rounds: the slots whose drafts
// share a verification forward. A group proposed at one
// tick opens the next; controller is the batch depth selection that proposed
// it, so its acceptance evidence and probe bookkeeping land with the verify.
// probed reports that the proposing tick ran its scheduled depth to the end,
// which is what lets a verified group advance that selection.
// scope holds the proposals' arrays across the tick boundary: the step's
// function scope ends with it, and the next tick's verify still reads them.
type specGroup struct {
	slots      []*batchSlot
	rounds     []draftRound
	controller *depthController
	probed     bool
	scope      *mlx.Scope
}

// memoryObserver samples host memory for history retention. Tests substitute
// fixed observations so assertions do not depend on the machine's free memory.
type memoryObserver interface {
	Read() (discover.MemoryHeadroom, error)
	Close()
}

type draftBatchSize struct {
	rows, drafting int
}

// batchDrafting learns shared-verification costs for each batch width and mix
// of drafting and plain rows. A round spans consecutive decode calls, including
// pipelined GPU work. Prefill, backpressure and shape transitions break samples.
type batchDrafting struct {
	depths         map[draftBatchSize]*depthController
	requests       []*batchRequest
	started        time.Time
	drafts         int
	previousDrafts int
}

func (b *batchDrafting) reset() {
	b.requests = nil
	b.interrupt()
}

// Interleaved work invalidates the timing sample. The same ready requests
// can still finish their scheduled probe on the next complete decode round.
func (b *batchDrafting) interrupt() {
	b.started = time.Time{}
}

func (b *batchDrafting) begin(slots []*batchSlot) *depthController {
	requests := make([]*batchRequest, len(slots))
	size := draftBatchSize{rows: len(slots)}
	block := false
	for i, slot := range slots {
		req := slot.request
		if req.spec == nil || req.spec.fixedDepth {
			b.reset()
			return nil
		}
		requests[i] = req
		if req.spec.enabled {
			size.drafting++
			block = req.spec.depth.block
		}
	}
	if size.drafting == 0 {
		b.reset()
		return nil
	}
	if b.depths == nil {
		b.depths = make(map[draftBatchSize]*depthController)
	}
	c := b.depths[size]
	if c == nil {
		c = newDepthController()
		c.plainTokens = float64(size.rows-size.drafting) / float64(size.drafting)
		c.drafterLimit = slots[0].speculation.drafter.draftLimit()
		b.depths[size] = c
	}
	same := slices.Equal(requests, b.requests)
	if block && !same {
		// The batch shape keeps its measured costs. A different group starts
		// a fresh probe schedule; each request's acceptance stays with its slot.
		c = c.forBlock()
		b.depths[size] = c
	}
	now := time.Now()
	if !b.started.IsZero() && same {
		if b.drafts == b.previousDrafts {
			c.cost.observe(b.drafts, now.Sub(b.started))
		}
		b.previousDrafts = b.drafts
	} else {
		b.previousDrafts = -1
	}
	b.requests, b.started, b.drafts = requests, now, c.scheduled
	if slog.Default().Enabled(context.Background(), logutil.LevelTrace) {
		logutil.Trace("mlx batch draft depth", "rows", len(slots), "drafting", size.drafting, "depth", b.drafts, "cost", c.cost.sampleString())
	}
	return c
}

// A block verifier uses one width for all drafting rows. Its throughput is the
// sum of their expected committed tokens plus one for each plain row, divided
// by the measured cost of the whole batch at that width.
func (b *batchDrafting) next(c *depthController) {
	if !c.block {
		c.next()
		return
	}
	frontier := 0
	for _, req := range b.requests {
		if req.spec.enabled {
			frontier = max(frontier, req.spec.depth.frontier())
		}
	}
	c.nextFor(min(frontier+1, c.drafterLimit), func(n int) float64 {
		var tokens float64
		for _, req := range b.requests {
			if req.spec.enabled {
				tokens += req.spec.depth.acc.expectedCommitted(n)
			} else {
				tokens++
			}
		}
		return tokens
	})
}

func (r *Runner) onMLX(ctx context.Context, f func() error) error {
	if r.mlxThread != nil {
		return r.mlxThread.Do(ctx, f)
	}
	return f()
}

func (s *batchScheduler) run(ctx context.Context, stop <-chan struct{}) error {
	r := s.r
	s.slots = make([]*batchSlot, max(1, r.parallel))
	defer func() {
		if s.snapshotTimer != nil {
			s.snapshotTimer.Stop()
		}
		if s.memory != nil {
			s.memory.Close()
		}
		r.snapshotLimitBytes = 0
	}()
	defer skipCleanupOnPanic(func() {
		_ = r.onMLX(context.Background(), func() error {
			mlx.Scoped(func() {
				for _, slot := range s.slots {
					if slot == nil {
						continue
					}
					if slot.request != nil {
						s.finish(slot, context.Canceled)
						close(slot.request.request.Responses)
					}
					if slot.evaluation != nil {
						s.finishEvaluation(slot, context.Canceled)
					}
					if slot.speech != nil {
						s.finishSpeech(slot, context.Canceled)
					}
				}
			})
			return nil
		})
		// Completed idle state must survive until its queued checkpoint is
		// published. Drain outside the worker: flush dispatches staging onto it.
		stop, cancel := context.WithTimeout(context.Background(), checkpointShutdownTimeout)
		if err := r.flushCheckpoints(stop); err != nil {
			slog.Debug("KV checkpoint drain incomplete at shutdown", "error", err)
		}
		cancel()
		_ = r.onMLX(context.Background(), func() error {
			mlx.Scoped(func() {
				for _, slot := range s.slots {
					if slot == nil {
						continue
					}
					if slot.cache != nil {
						slot.cache.close()
					}
					if slot.scoreCache != nil {
						slot.scoreCache.close()
					}
					slot.releaseAdapter(r.checkpoints)
				}
			})
			return nil
		})
	})
	slog.Info("MLX request scheduler", "parallel", r.parallel, "drafting", "shared-verification", "attention", "per-request")
rounds:
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-stop:
			return context.Canceled
		default:
		}
		snapshotChanged := false
		var pending queuedRequest
		var incoming chan queuedRequest
		active := false
		for _, slot := range s.slots {
			if slot == nil || !slot.busy() {
				incoming = r.Requests
			} else {
				active = true
			}
		}
		var maintenance <-chan time.Time
		if s.snapshotTimer != nil {
			maintenance = s.snapshotTimer.C
		}
		if !active {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-stop:
				continue rounds
			case pending = <-incoming:
			case <-r.checkpoints.wake():
			case <-r.checkpoints.timer():
			case <-maintenance:
				snapshotChanged = true
			}
		} else {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-stop:
				continue rounds
			case pending = <-incoming:
			case <-maintenance:
				snapshotChanged = true
			default:
			}
		}
		progressed := false
		err := r.onMLX(ctx, func() error {
			measure := false
			var before, peak int
			mlx.Scoped(func() {
				admitted := false
				if pending != nil {
					if _, generation := pending.(request); generation && !active {
						mlx.ResetPeakMemory()
					}
					admitted = s.admit(pending)
					progressed = true
				}
				// Coalesce already waiting callers without delaying the first one.
				// Admission trims with the incoming prefix in view. Do not let a
				// simultaneous timer wake discard it before lookup.
				admitted = s.admitPending() || admitted
				if snapshotChanged && !admitted {
					s.trimSnapshots(nil, -1, 0)
				}
				step := func() {
					worked := s.step()
					progressed = progressed || worked
					caches := s.cacheSlots()
					r.checkpoints.release(caches, r.checkpoints.maintain(caches))
				}
				measure = s.hasPrefixCache() && s.memory != nil
				if measure {
					before = mlx.ActiveMemory()
					peak = mlx.MeasurePeakMemory(step)
				} else {
					step()
				}
			})
			if measure {
				// Reserve transient workspace and growth of live cache buffers.
				// Prefill buffers can be larger than their decode-time state.
				s.snapshotWorkspace = max(s.snapshotWorkspace, int64(peak-before))
			}
			// Release unused allocator buffers after the round's temporaries
			// are freed, once all responses have drained.
			for _, slot := range s.slots {
				if slot != nil && slot.busy() {
					return nil
				}
			}
			if s.keepScratch && mlx.MetalIsAvailable() {
				mlx.DefaultStream().Synchronize()
				if mlx.CacheMemory() <= scoreScratchLimit {
					return nil
				}
			}
			mlx.ClearCache()
			return nil
		})
		if err != nil {
			// Dispatch failed before admission; no slot owns this request yet.
			if pending != nil {
				pending.reject(err)
			}
			return err
		}
		if active && !progressed {
			// Only backpressure or a grammar compile can leave an admitted request
			// idle. This bounded wait also notices cancellation without GPU work.
			// With no active request, the loop already waits for work or disk I/O.
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-stop:
				continue rounds
			case <-time.After(2 * time.Millisecond):
			}
		}
	}
}

func (s *batchScheduler) admit(pending queuedRequest) bool {
	if err := pending.context().Err(); err != nil {
		pending.reject(err)
		return false
	}
	// Choose the destination before trimming so retention uses the same local
	// cache and peer-checkpoint rules as the request that follows.
	index := s.selectSlot(pending)
	if err := s.prepareSlot(index, pending); err != nil {
		pending.reject(err)
		return false
	}
	switch req := pending.(type) {
	case request:
		s.admitGeneration(req, index)
	case *evaluationRequest:
		s.admitEvaluation(req, index)
	case *speechRequest:
		s.admitSpeech(req)
	default:
		panic("unknown scheduler request type")
	}
	// The first prefix cache is created during admission. Seed the observation
	// before its first forward so that any resulting compression remains visible.
	if s.snapshotTimer == nil {
		s.trimSnapshots(pending, index, 0)
	}
	return true
}

// Prefer the longest prefix for this adapter, then an empty slot, then eviction.
func (s *batchScheduler) selectSlot(pending queuedRequest) int {
	var keys []uint32
	req, generation := pending.(request)
	if generation {
		keys = effectiveKeyTokens(req.Tokens, req.MediaItems)
	}
	ref := requestAdapter(pending)
	best, bestMatch, fallback := -1, -1, -1
	for i, slot := range s.slots {
		if slot != nil && slot.busy() {
			continue
		}
		if slot.adapterRef() != ref {
			if fallback == -1 || slot == nil && s.slots[fallback] != nil {
				fallback = i
			}
			continue
		}
		matched := 0
		if len(keys) > 0 && slot != nil && slot.cache != nil && slot.cache.root != nil {
			plan := slot.cache.prefillPlan(len(req.Tokens), req.MediaItems)
			_, matched = findBestMatch(slot.cache.root, plan.tag(slot.cache.key(keys)))
			matched = plan.restoreOffset(matched)
		}
		if matched > bestMatch {
			best, bestMatch = i, matched
		}
	}
	if best == -1 {
		return fallback
	}
	return best
}

func (s *batchScheduler) admitGeneration(request request, best int) {
	s.keepScratch = false
	if err := request.Ctx.Err(); err != nil {
		request.reject(err)
		return
	}
	slot := s.slots[best]
	if slot == nil {
		slot = &batchSlot{id: best}
		s.slots[best] = slot
	}
	r := slot.runner(s.r)
	if slot.cache == nil {
		targets := r.Model.NewCaches()
		var draft []cache.Cache
		if s.r.spec != nil {
			draft = newDraftCaches(s.r.spec.draft)
		}
		slot.targets = targets
		slot.cache = newPrefixCache(slices.Concat(targets, draft))
		slot.cache.adapter = slot.adapterRef()
		_, slot.cache.alignPrefill = r.Model.(snapshotAlignedPrefill)
		slot.cache.limitBytes = s.r.snapshotLimit()
		if s.r.spec != nil {
			// The draft is shared. The slot's target verifies its proposals.
			slot.speculation = newSpeculation(r, slot.id, s.r.spec.draft, targets, draft)
			slot.cache.draftLookahead = s.r.cache.draftLookahead
		}
		s.slots[best] = slot
	}
	req := &batchRequest{request: request}
	if request.JSONDocument {
		m, ok := r.Model.(model.GroundingModel)
		if !ok {
			request.reject(fmt.Errorf("model does not support grounding document output"))
			return
		}
		items := make([]*model.PreparedItem, len(request.MediaItems))
		for i, item := range request.MediaItems {
			items[i] = item.item
		}
		var err error
		req.grounding, err = m.NewGrounding(request.Tokens, items)
		if err != nil {
			if req.grounding != nil {
				req.grounding.Close()
			}
			request.reject(err)
			return
		}
	}
	var peers []*prefixCache
	for _, other := range s.slots {
		if other != nil && other != slot && other.adapter == slot.adapter && other.cache != nil {
			peers = append(peers, other.cache)
		}
	}
	if req.grounding != nil && len(request.MediaItems) > 0 {
		req.session = slot.cache.beginAt(request.Tokens, request.MediaItems, 0)
	} else {
		req.session = slot.cache.begin(request.Tokens, request.MediaItems, peers...)
	}
	slot.request = req
	if event, ok := s.chooseRestore(slot); ok {
		if err := s.startRestore(event); err == nil {
			return
		} else {
			slog.Debug("KV disk restore missed; recomputing", "error", err)
		}
	}
	s.startPrefill(slot)
}

// A checkpoint is identified by a prefix of the already admitted request, not
// by a rank-local filename. Request identity and slot assignment are shared by
// ranks; the prefix length selects the same tokens and media on each one.
// Slot uses cacheSlots numbering: generation at slot*2, scoring at slot*2+1.
type checkpointRestoreStart struct {
	Slot   int
	Tokens int
}

type checkpointRestoreFinished struct {
	Slot     int
	Restored bool
}

func (s *batchScheduler) chooseRestore(slot *batchSlot) (checkpointRestoreStart, bool) {
	index := 2 * slot.id
	var session *cacheSession
	var maxReuse int
	if slot.evaluation != nil {
		session = slot.evaluation.state.session
		if session == nil {
			return checkpointRestoreStart{}, false
		}
		index++
		maxReuse = len(session.inputs)
	} else {
		// Grounding must capture image features during prefill; KV alone
		// cannot restore that request state.
		if slot.request.grounding != nil && len(slot.request.request.MediaItems) > 0 {
			return checkpointRestoreStart{}, false
		}
		session = slot.request.session
		maxReuse = len(session.inputs) - 1
	}
	d := s.r.checkpoints.open(session.cache)
	saved := d.findRestore(session.cache, session.inputs, session.items, maxReuse, len(session.inputs)-len(session.remaining))
	if saved == nil {
		return checkpointRestoreStart{}, false
	}
	return checkpointRestoreStart{Slot: index, Tokens: len(saved.record.Keys)}, true
}

func (s *batchScheduler) startRestore(event checkpointRestoreStart) error {
	slot := s.slots[event.Slot/2]
	var session *cacheSession
	if event.Slot%2 == 0 {
		session = slot.request.session
	} else {
		session = slot.evaluation.state.session
	}
	d := s.r.checkpoints.open(session.cache)
	p := d.restore(session.cache, session.inputs, session.items, event.Tokens, event.Tokens-1)
	if p == nil {
		return fmt.Errorf("checkpoint for cache slot %d at token %d unavailable", event.Slot, event.Tokens)
	}
	if event.Slot%2 == 0 {
		slot.request.restore = p
	} else {
		slot.evaluation.state.restore = p
	}
	return nil
}

// restoreStepBudget bounds the time one scheduler step spends restoring a
// checkpoint before other slots decode again.
var restoreStepBudget = 20 * time.Millisecond

// restoreProgress reports only local readiness. A split must combine all ranks'
// reports before applying one shared completion; a local miss cannot authorize
// one rank to prefill while another rank resumes decoding.
func (s *batchScheduler) restoreProgress(slot *batchSlot) (checkpointRestoreFinished, bool) {
	index := 2 * slot.id
	var p *checkpointRestore
	var ctx context.Context
	if slot.evaluation != nil {
		index++
		p, ctx = slot.evaluation.state.restore, slot.evaluation.request.ctx
	} else {
		p, ctx = slot.request.restore, slot.request.request.Ctx
	}
	var done bool
	var err error
	if s.r.restoreAllLayers {
		done, err = p.stepAll(ctx)
	} else {
		// Restore layers for up to restoreStepBudget, then yield to decoding
		// slots. One layer a step would stretch a short restore over as many
		// steps as the model has layers, often longer than recomputing the
		// prefix would take.
		done, err = p.stepFor(ctx, restoreStepBudget)
	}
	if done && err != nil {
		slog.Debug("KV disk restore missed; recomputing", "error", err)
	}
	return checkpointRestoreFinished{Slot: index, Restored: err == nil}, done
}

func (s *batchScheduler) finishRestore(event checkpointRestoreFinished) error {
	slot := s.slots[event.Slot/2]
	var p *checkpointRestore
	if event.Slot%2 == 0 {
		p = slot.request.restore
	} else {
		p = slot.evaluation.state.restore
	}
	if event.Restored {
		if err := p.commit(); err != nil {
			return fmt.Errorf("checkpoint for cache slot %d: %w", event.Slot, err)
		}
	}
	p.close(event.Restored)
	if event.Slot%2 != 0 {
		evaluation := slot.evaluation.state
		evaluation.restore = nil
		if err := slot.evaluation.request.ctx.Err(); err != nil {
			return err
		}
		evaluation.session = slot.scoreCache.beginScore(evaluation.input.Tokens, evaluation.session.items)
		evaluation.preparePrefill()
		return nil
	}
	req := slot.request
	req.restore = nil
	if err := req.request.Ctx.Err(); err != nil {
		s.finish(slot, err)
		return nil
	}
	req.session = slot.cache.begin(req.request.Tokens, req.request.MediaItems)
	s.startPrefill(slot)
	return nil
}

func (s *batchScheduler) startPrefill(slot *batchSlot) {
	req := slot.request
	r := slot.runner(s.r)
	req.media = r.openMedia(req.request)
	req.spec = slot.speculation.open(req.request, req.media.rowLayout())
	req.prefill = r.newPrefill(req.session, req.spec, req.media)
	if req.grounding != nil && len(req.request.MediaItems) > 0 {
		req.media.grounding = req.grounding
		req.prefill.grounding = req.grounding
	}
}

func (s *batchScheduler) finish(slot *batchSlot, err error) {
	req := slot.request
	if req.finished {
		return
	}
	if req.restore != nil {
		req.restore.close(false)
		req.restore = nil
	}
	if req.decoder != nil {
		results, _, drainErr := req.decoder.drain()
		if req.grounding != nil && err == nil {
			err = drainErr
		}
		for _, result := range results {
			req.session.outputs = append(req.session.outputs, result.Token.Int())
		}
		req.decoder.close()
	} else if req.prefill != nil {
		p := req.prefill
		req.spec.settle(mlx.FromValues(p.session.remaining[p.processed:p.processed+1], 1))
	}
	if req.output != nil {
		s.r.Sampler.Remove(slot.id)
	}
	req.spec.close()
	if req.spec != nil && req.spec.failedVerification {
		// Discard uncommitted writes. Previously saved prefixes remain available on retry.
		slot.cache.switchToPath([]*trieNode{slot.cache.root}, 0)
	} else {
		if req.grounding != nil && len(req.request.MediaItems) > 0 {
			// Generated embeddings depend on selections absent from token keys.
			// Retain only prompt KV, including the drafter's look-ahead boundary.
			limit := min(slot.cache.minCacheOffset(), max(0, len(req.session.inputs)-slot.cache.draftLookahead))
			slot.cache.rewind(limit)
			slot.cache.alignCaches()
		}
		req.session.close()
		if err == nil {
			s.r.checkpoints.completed(req.session)
		}
	}
	if slog.Default().Enabled(req.request.Ctx, logutil.LevelTrace) {
		slot.cache.dumpTree()
	}
	req.media.close()
	req.request.Grammar.close()
	var responses []CompletionResponse
	if err == nil && req.grounding != nil {
		err = req.request.Ctx.Err()
	}
	if err == nil {
		final := req.output.finish()
		if req.grounding != nil {
			var document string
			document, err = req.grounding.Document(req.session.outputs[:req.output.generated], final.DoneReason != 0)
			if err == nil {
				responses, err = documentResponses(document, final)
			}
		} else {
			responses = []CompletionResponse{final}
		}
	}
	if req.grounding != nil {
		req.grounding.Close()
		req.grounding = nil
	}
	req.finished = true
	if err != nil {
		req.responses = append(req.responses, CompletionResponse{Error: completionStatusError(err)})
	} else {
		req.responses = append(req.responses, responses...)
	}
	slog.Debug("MLX batch request finished", "slot", slot.id, "memory", mlx.Memory{})
}

func (s *batchScheduler) step() bool {
	progressed := false
	if s.flushDue() {
		s.flushPending()
		progressed = true
	}
	for _, slot := range s.slots {
		if slot == nil || slot.request == nil {
			continue
		}
		req := slot.request
		if err := req.request.Ctx.Err(); err != nil {
			s.finish(slot, err)
			req.responses = nil
		}
		for len(req.responses) > 0 {
			select {
			case req.request.Responses <- req.responses[0]:
				req.responses = req.responses[1:]
				progressed = true
			default:
				goto blocked
			}
		}
	blocked:
		if req.finished && len(req.responses) == 0 {
			close(req.request.Responses)
			slot.request = nil
			progressed = true
		}
	}
	for _, slot := range s.slots {
		if slot != nil && slot.evaluation != nil {
			if err := slot.evaluation.request.ctx.Err(); err != nil {
				s.finishEvaluation(slot, err)
				progressed = true
			}
		}
	}
	// At most one generation prompt chunk or scoring/embedding forward per decode round.
	// Rotate across both kinds so neither can starve the other.
	for n := range len(s.slots) {
		i := (s.nextPrefill + n) % len(s.slots)
		slot := s.slots[i]
		if slot != nil && slot.evaluation != nil {
			s.nextPrefill = (i + 1) % len(s.slots)
			s.drafting.interrupt()
			s.stepEvaluation(slot)
			progressed = true
			break
		}
		if slot != nil && slot.request != nil && slot.request.restore != nil {
			if event, ready := s.restoreProgress(slot); ready {
				if err := s.finishRestore(event); err != nil {
					s.finish(slot, err)
				}
			}
			progressed = true
			s.nextPrefill = (i + 1) % len(s.slots)
			break
		}
		if slot == nil || slot.request == nil || slot.request.finished || slot.request.prefill == nil {
			continue
		}
		req := slot.request
		s.drafting.interrupt()
		before := req.prefill.processed
		ready, err := req.prefill.step(req.request.Ctx)
		progressed = progressed || req.prefill.processed != before
		s.nextPrefill = (i + 1) % len(s.slots)
		if err != nil {
			s.finish(slot, err)
			break
		}
		if ready {
			if req.promptEval == 0 {
				req.promptEval = time.Since(req.prefill.started)
			}
			// Compilation runs concurrently; do not block the MLX worker waiting on it.
			compiled := true
			if c := req.request.Grammar; c != nil {
				select {
				case <-c.done:
				default:
					compiled = false
				}
			}
			if !compiled {
				break
			}
			progressed = true
			req.grammar, err = req.request.Grammar.resolve(req.request.Ctx)
			if err != nil {
				s.finish(slot, err)
				break
			}
			// Include final cache settlement, but exclude the grammar wait.
			started := time.Now()
			seed := req.prefill.seed()
			req.promptEval += time.Since(started)
			r := slot.runner(s.r)
			r.Sampler.Add(slot.id, req.request.SamplerOpts, req.request.Tokens)
			if req.grounding != nil && len(req.request.MediaItems) > 0 {
				req.decoder = newGroundingDecoder(r, slot.id, req.spec, slot.targets, seed, req.prefill.position, req.media.rowLayout(), req.grounding)
			} else if req.spec != nil {
				req.decoder = req.spec.decoder(seed, req.prefill.position, req.grammar)
			} else {
				req.decoder = r.pipelinedDecoder(slot.id, nil, slot.targets, seed.ExpandDims(-1), req.prefill.position, req.media.rowLayout(), req.grammar)
			}
			req.output = newGenerationOutput(s.r, req.request, req.session, req.promptEval)
			req.prefill = nil
		}
		break
	}
	if s.decodeSpeech() {
		s.drafting.interrupt()
		progressed = true
	}
	var ready []*batchSlot
	active := 0
	hasGrounding := false
	for _, slot := range s.slots {
		if slot == nil || slot.request == nil || slot.request.finished {
			continue
		}
		active++
		if slot.request.prefill == nil && slot.request.restore == nil && len(slot.request.responses) == 0 {
			// Adapter matmuls need an individual forward to keep rounding
			// independent of the other rows in a batch.
			if slot.adapter != nil {
				req := slot.request
				s.drafting.interrupt()
				results, err := req.decoder.next(req.output.limit - req.output.generated)
				s.emit(slot, results, err)
				progressed = true
				continue
			}
			ready = append(ready, slot)
			if _, ok := slot.request.decoder.(*groundingDecoder); ok {
				hasGrounding = true
			}
		}
	}
	if len(ready) == 0 && len(s.pending) == 0 {
		s.drafting.reset()
		return progressed
	}
	var err error
	if hasGrounding {
		err = s.decodeWithGrounding(ready, active)
	} else {
		err = s.decode(ready, active)
	}
	if err != nil {
		// Cache compatibility is checked before a shared forward writes state.
		// Fail this cohort without leaving an idle HTTP server waiting forever.
		for _, slot := range ready {
			s.finish(slot, err)
		}
	}
	return true
}

func (s *batchScheduler) emit(slot *batchSlot, results []sample.Result, err error) {
	s.deliver(s.consume(slot, results, err))
}

// consume records a round's results against its request's output, detecting
// every way they finish it, and holds the responses for deliver.
func (s *batchScheduler) consume(slot *batchSlot, results []sample.Result, err error) heldEmit {
	h := heldEmit{slot: slot, err: err, finishes: err != nil}
	if err != nil {
		return h
	}
	output := slot.request.output
	before := output.generated
	h.responses, h.finishes = output.consume(results)
	h.clearCache = output.generated/256 != before/256
	return h
}

func (s *batchScheduler) deliver(h heldEmit) {
	if h.err != nil {
		s.finish(h.slot, h.err)
		return
	}
	req := h.slot.request
	req.responses = append(req.responses, h.responses...)
	if h.finishes {
		s.finish(h.slot, nil)
	} else if h.clearCache {
		mlx.ClearCache()
	}
}

// decodeWithGrounding advances grounding rows individually before ordinary rows.
// Keep ready intact so the caller can fail the complete cohort on an error.
func (s *batchScheduler) decodeWithGrounding(ready []*batchSlot, active int) error {
	ordinary := make([]*batchSlot, 0, len(ready))
	for _, slot := range ready {
		if d, ok := slot.request.decoder.(*groundingDecoder); ok {
			s.drafting.interrupt()
			results, err := d.next(slot.request.output.limit - slot.request.output.generated)
			s.emit(slot, results, err)
		} else {
			ordinary = append(ordinary, slot)
		}
	}
	if len(ordinary) == 0 {
		s.drafting.reset()
		return nil
	}
	return s.decode(ordinary, active)
}

// decode advances ordinary ready requests, grouping speculative rounds for a
// shared target forward when multiple requests are active. Every round is
// proposed at one tick and verified at the top of the next, whatever its
// drafter: its drafts run across the tick boundary, and the accept's host
// work lands under the drafts the next tick proposes instead of idling the
// GPU between rounds. Proposals, sampling and rollback still belong to each
// request. Plain rows keep their pipelined forward; no request waits for a
// peer to choose the same depth.
func (s *batchScheduler) decode(ready []*batchSlot, active int) error {
	// A prefilling or backpressured peer still affects decode costs. Only a
	// request running alone may use and train its isolated depth controller.
	if len(s.pending) == 0 && active == 1 {
		s.drafting.reset()
		slot := ready[0]
		req := slot.request
		results, err := req.decoder.next(req.output.limit - req.output.generated)
		s.emit(slot, results, err)
		return nil
	}
	if s.r.spec == nil {
		return s.decodePlain(ready)
	}
	// Stage 1 — verify the rounds the last tick proposed. Their drafts have
	// run under the tick boundary, so the cut readback finds them done or
	// nearly. The results are consumed but their delivery is held: it lands
	// under the drafts this tick proposes next, together with each round's
	// deferred rollback, instead of idling the GPU at the round boundary.
	held := s.verifyPending()
	finished := make(map[*batchSlot]bool)
	for _, h := range held {
		finished[h.slot] = h.finishes
	}
	if active == 1 {
		// The last peer left; complete the held round on the spot and hand the
		// request back to its isolated decoder, whose next tick takes the
		// single-request path again.
		s.drafting.reset()
		for _, h := range held {
			h.slot.request.spec.drainRollback()
			s.deliver(h)
		}
		for _, slot := range ready {
			// The held emits have already finished every request they complete.
			if slot.request.finished {
				continue
			}
			req := slot.request
			results, err := req.decoder.next(req.output.limit - req.output.generated)
			s.emit(slot, results, err)
		}
		return nil
	}

	// Stage 2 — propose the next round for the ready requests, filing groups
	// that the next tick verifies. Drafts dispatch now, so everything stage 1
	// held rides under their GPU window. A slot a held round completes
	// proposes nothing more.
	var plain []*batchSlot
	proposing := make([]*batchSlot, 0, len(ready))
	for _, slot := range ready {
		if !finished[slot] {
			proposing = append(proposing, slot)
		}
	}
	ready = proposing
	controller := s.drafting.begin(ready)
	var groups []specGroup
	// fileRound attaches a proposal to its group: one group for the rounds
	// that verify packed, an equal-depth group for the rest.
	fileRound := func(slot *batchSlot, d *speculativeDecoder, candidates *draftCandidates) {
		n := candidates.tokens.Dim(1)
		packed := d.s.verifiesPacked()
		i := slices.IndexFunc(groups, func(g specGroup) bool {
			if g.rounds[0].s.verifiesPacked() != packed {
				return false
			}
			return packed || g.rounds[0].candidates.tokens.Dim(1) == n
		})
		if i < 0 {
			i = len(groups)
			groups = append(groups, specGroup{})
		}
		groups[i].slots = append(groups[i].slots, slot)
		groups[i].rounds = append(groups[i].rounds, draftRound{d.s, &d.position, d.current, candidates, d.grammar})
		if groups[i].scope == nil {
			groups[i].scope = mlx.NewScope()
		}
		groups[i].scope.Attach(candidates.Arrays()...)
	}
	// proposeSlot drafts one request on its own and files the result.
	proposeSlot := func(slot *batchSlot, d *speculativeDecoder, limit int) {
		remaining := slot.request.output.limit - slot.request.output.generated
		candidates := d.s.drafter.propose(d.current.Token, min(limit, remaining-1))
		if candidates == nil {
			s.drafting.interrupt()
			plain = append(plain, slot)
			return
		}
		mlx.AsyncEval(candidates.Arrays()...)
		if candidates.tokens.Dim(1) != limit {
			s.drafting.interrupt()
		}
		fileRound(slot, d, candidates)
	}
	// Full-depth drafting requests can share one draft forward; the batched
	// proposal runs before the per-slot loop, and every slot it did not take
	// falls back to its own propose.
	batchedProposals := s.proposeDFlash(ready, controller)
	if batchedProposals == nil {
		batchedProposals = s.proposeMTP(ready, controller)
	}
	for _, slot := range ready {
		req := slot.request
		d, ok := req.decoder.(*speculativeDecoder)
		limit := 0
		if ok {
			limit = d.s.limit
			if controller != nil && d.s.enabled {
				limit = controller.scheduled
			}
		}
		if !ok || limit == 0 {
			plain = append(plain, slot)
			continue
		}
		// Keep the isolated depth controller's timings free of peer work.
		// Batch depth selection never changes the isolated controller's limit.
		d.s.lastRoundStart = time.Time{}
		d.s.prevDrafts, d.s.roundDrafts = -1, -1
		if d.inner != nil {
			s.drafting.interrupt()
			results, err := d.resume()
			if err == nil {
				d.advance(results[len(results)-1])
			}
			s.emit(slot, results, err)
			continue
		}
		if candidates := batchedProposals[slot]; candidates != nil {
			if candidates.tokens.Dim(1) != limit {
				s.drafting.interrupt()
			}
			fileRound(slot, d, candidates)
			continue
		}
		proposeSlot(slot, d, limit)
	}
	for _, g := range groups {
		g.controller = controller
		s.pending = append(s.pending, g)
	}

	// Stage 3 — the held rounds complete under the drafts this tick
	// dispatched: their deferred rollbacks land at the widest point of the
	// draft's GPU window, then the emissions follow, ahead of the plain rows'
	// forward so a slot that verified at stage 1 and parked at stage 2 never
	// emits its plain token ahead of the held results.
	for _, h := range held {
		h.slot.request.spec.drainRollback()
	}
	for _, h := range held {
		s.deliver(h)
	}
	err := s.decodePlain(plain)
	if err != nil {
		s.drafting.reset()
	}
	// A tick that a parked hand-off or a short draft interrupted did not run
	// its scheduled depth in full, so the depth selection holds until a
	// complete round consumes it; a tick that filed nothing waits on no
	// verify and advances its selection now.
	probed := controller != nil && !s.drafting.started.IsZero()
	for i := range s.pending {
		s.pending[i].probed = probed
	}
	if len(s.pending) == 0 && probed {
		s.drafting.next(controller)
	}
	return err
}

// heldEmit is a consumed round whose delivery waits until the tick's next
// proposal has dispatched. finishes reports that the round completes its
// request: an error, a terminator, a stop string or the spent output budget.
type heldEmit struct {
	slot       *batchSlot
	responses  []CompletionResponse
	err        error
	finishes   bool
	clearCache bool
}

// verifyPending verifies the rounds the last tick proposed and returns them
// consumed but undelivered.
func (s *batchScheduler) verifyPending() []heldEmit {
	var held []heldEmit
	// With other requests in the batch, the next tick drafts them together
	// and would discard a block drafted behind one verification.
	requests := 0
	for _, slot := range s.slots {
		if slot != nil && slot.request != nil && !slot.request.finished {
			requests++
		}
	}
	verify := func(g specGroup) (complete bool) {
		defer g.scope.Close()
		var live specGroup
		for i, round := range g.rounds {
			slot := g.slots[i]
			// A canceled or completed slot never verifies its pending round:
			// its finish closed the decoder, which settled the drafter and
			// drained the round's rollback.
			if slot.request == nil || slot.request.finished {
				continue
			}
			live.slots = append(live.slots, slot)
			live.rounds = append(live.rounds, round)
		}
		if len(live.rounds) == 0 {
			// Nothing completed: the timing sample is void, and the depth
			// selection holds until a complete round consumes its probe.
			s.drafting.interrupt()
			return
		}
		cutRounds(live.rounds)
		remaining := 0
		if requests == 1 {
			out := live.slots[0].request.output
			remaining = out.limit - out.generated
		}
		outcomes := s.r.acceptDrafts(live.rounds, remaining)
		for i, out := range outcomes {
			slot := live.slots[i]
			d := slot.request.decoder.(*speculativeDecoder)
			if out.err == nil {
				d.s.recordRound(live.rounds[i].candidates.tokens.Dim(1), out.accepted)
				if g.controller != nil {
					evidence := g.controller.acc
					if g.controller.block {
						evidence = d.s.depth.acc
					}
					evidence.observe(out.observed, out.accepted)
				}
				d.advance(out.results[len(out.results)-1])
			}
			held = append(held, s.consume(slot, out.results, out.err))
		}
		return true
	}
	verified := false
	for _, g := range s.pending {
		verified = verify(g) || verified
	}
	if verified && s.pending[0].probed {
		// The groups one tick files share its depth selection, and a round
		// verified to the end is what advances it.
		s.drafting.next(s.pending[0].controller)
	}
	s.pending = nil
	return held
}

// flushDue reports whether the rounds the last tick proposed complete before
// this tick's responses go out, instead of under its next proposal: one
// carries a request's first token, or a prompt chunk or scoring forward runs
// this tick and would hold every emit behind it.
func (s *batchScheduler) flushDue() bool {
	if len(s.pending) == 0 {
		return false
	}
	for _, g := range s.pending {
		for _, slot := range g.slots {
			if req := slot.request; req != nil && !req.finished && req.output.generated == 0 {
				return true
			}
		}
	}
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		if slot.evaluation != nil {
			return true
		}
		if req := slot.request; req != nil && !req.finished && req.prefill != nil {
			return true
		}
	}
	return false
}

// flushPending verifies the rounds the last tick proposed and emits them now.
func (s *batchScheduler) flushPending() {
	held := s.verifyPending()
	for _, h := range held {
		h.slot.request.spec.drainRollback()
	}
	for _, h := range held {
		s.deliver(h)
	}
}

// proposeDFlash shares proposal forwards without changing their trained
// width or the shared verification depth. Pipeline handoffs, short remaining
// budgets and singletons continue through the ordinary proposal path. Large
// prefill tails also run alone rather than padding every peer's feature input.
func (s *batchScheduler) proposeDFlash(ready []*batchSlot, controller *depthController) map[*batchSlot]*draftCandidates {
	if _, ok := s.r.spec.draft.(dflashBatchModel); !ok {
		return nil
	}
	depth := dflash2Depth
	if controller != nil {
		if !controller.block || controller.scheduled == 0 {
			return nil
		}
		depth = controller.scheduled
	}
	var slots []*batchSlot
	var sessions []*dflashDraftSession
	var current []*mlx.Array
	// When every lane cuts and none verifies packed, cutRounds keeps at most
	// batchDraftCap drafts, so only that prefix is projected and selected.
	// The forward still runs every mask: their count changes a bidirectional
	// draft.
	capped := true
	for _, slot := range ready {
		d, ok := slot.request.decoder.(*speculativeDecoder)
		if !ok || d.inner != nil || !d.s.enabled ||
			(!d.s.fixedDepth && (controller == nil || !d.s.depth.block)) ||
			(d.s.fixedDepth && d.s.limit != dflash2Depth) ||
			slot.request.output.limit-slot.request.output.generated <= depth {
			continue
		}
		session, ok := d.s.drafter.(*dflashDraftSession)
		if !ok || session.drafter.blockSize-1 < depth || session.ctxOffset+session.pendingCount == 0 || session.pendingCount > session.drafter.blockSize {
			continue
		}
		slots = append(slots, slot)
		sessions = append(sessions, session)
		current = append(current, d.current.Token)
		capped = capped && d.s.cutsDrafts() && !d.s.verifiesPacked()
	}
	if len(slots) < 2 {
		return nil
	}
	selected := depth
	if capped {
		selected = min(depth, batchDraftCap)
	}
	candidates := proposeDFlashBatch(sessions, current, depth, selected)
	logutil.Trace("mlx batch draft", "rows", len(slots), "depth", depth)
	bySlot := make(map[*batchSlot]*draftCandidates, len(slots))
	for i, slot := range slots {
		bySlot[slot] = candidates[i]
	}
	return bySlot
}

// proposeMTP shares autoregressive draft steps using the existing row caches.
func (s *batchScheduler) proposeMTP(ready []*batchSlot, controller *depthController) map[*batchSlot]*draftCandidates {
	if controller == nil || controller.block || controller.scheduled == 0 {
		return nil
	}
	depth := controller.scheduled
	var slots []*batchSlot
	var sessions []*mtpDraftSession
	var current []*mlx.Array
	for _, slot := range ready {
		d, ok := slot.request.decoder.(*speculativeDecoder)
		if !ok || d.inner != nil || !d.s.enabled || slot.request.output.limit-slot.request.output.generated <= depth {
			continue
		}
		session, ok := d.s.drafter.(*mtpDraftSession)
		if !ok || session.frontierHidden == nil {
			continue
		}
		slots, sessions, current = append(slots, slot), append(sessions, session), append(current, d.current.Token)
	}
	if len(sessions) < 2 {
		return nil
	}
	candidates := proposeMTPBatch(sessions, current, depth)
	bySlot := make(map[*batchSlot]*draftCandidates, len(slots))
	for i, slot := range slots {
		bySlot[slot] = candidates[i]
	}
	return bySlot
}

// decodePlain advances pipelined rows together, including requests whose draft
// head is parked or disabled by their sampling options.
func (s *batchScheduler) decodePlain(ready []*batchSlot) error {
	var slots []*batchSlot
	var decoders []*pipelinedDecoder
	for _, slot := range ready {
		// A held emit can finish a request filed here.
		if slot.request.finished {
			continue
		}
		var d *pipelinedDecoder
		switch decoder := slot.request.decoder.(type) {
		case *speculativeDecoder:
			d = decoder.pipeline()
		case *pipelinedDecoder:
			d = decoder
		}
		if d.err != nil {
			s.finish(slot, d.err)
			continue
		}
		slots = append(slots, slot)
		decoders = append(decoders, d)
	}
	if len(slots) == 0 {
		return nil
	}
	ids := make([]*mlx.Array, len(slots))
	offsets, lengths := make([]int32, len(slots)), make([]int32, len(slots))
	owners := make([][]cache.Cache, len(slots))
	slotIDs := make([]int, len(slots))
	var layout []any
	for i, d := range decoders {
		ids[i] = d.pending.Token
		offsets[i], lengths[i] = int32(d.position), 1
		owners[i], slotIDs[i] = d.caches, d.slotID
		if len(d.layout) > 0 {
			if layout == nil {
				layout = make([]any, len(slots))
			}
			layout[i] = d.layout[0]
		}
	}
	layers, err := cache.Batch(owners)
	if err != nil {
		return err
	}
	tokens := mlx.Concatenate(ids, 0).Reshape(len(slots), 1)
	b := &batch.Batch{InputIDs: tokens, SeqOffsets: offsets, SeqQueryLens: lengths, Layout: layout}
	hidden, aux := s.r.Model.Forward(b, layers)
	masked := false
	for _, d := range decoders {
		masked = masked || s.r.grammarEngine.hasGrammar(d.grammars)
	}
	logits := s.r.shortListUnembed(hidden, masked, slotIDs...)
	constrained := false
	for i, d := range decoders {
		if d.spec != nil {
			d.spec.committed(tokens.Slice(mlx.Slice(i, i+1), mlx.Slice()), aux.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), d.position, nil)
		}
		d.position++
		constrained = constrained || s.r.grammarEngine.hasGrammar(d.grammars)
	}
	if constrained {
		rows := make([]*mlx.Array, len(decoders))
		for i, d := range decoders {
			rows[i] = d.constrain(logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()), d.pending.Token)
		}
		logits = mlx.Concatenate(rows, 0)
	}
	next := s.r.Sampler.Sample(slotIDs, logits.Squeeze(1))
	arrays := next.Arrays()
	for _, layer := range layers {
		if layer != nil {
			arrays = append(arrays, layer.State()...)
		}
	}
	// Finish compact state copies even if a reader stalls before its next round.
	mlx.AsyncEval(arrays...)
	logutil.Trace("mlx batch decode", "rows", len(slots), "slots", slotIDs, "offsets", offsets)
	for i, slot := range slots {
		d := decoders[i]
		previous := d.pending
		d.pending = sampleRow(next, i)
		d.scope.Attach(d.pending.Arrays()...)
		d.scope.Detach(previous.Arrays()...)
		if spec, ok := slot.request.decoder.(*speculativeDecoder); ok {
			spec.batched(previous)
		}
		s.emit(slot, []sample.Result{previous}, nil)
	}
	return nil
}

func sampleRow(result sample.Result, row int) sample.Result {
	slice := func(a *mlx.Array) *mlx.Array {
		if a == nil {
			return nil
		}
		return a.Slice(mlx.Slice(row, row+1), mlx.Slice())
	}
	return sample.Result{Token: result.Token.Slice(mlx.Slice(row, row+1)), Logprob: slice(result.Logprob), TopTokens: slice(result.TopTokens), TopLogprobs: slice(result.TopLogprobs)}
}

func (s *batchScheduler) admitPending() bool {
	admitted := false
	free := 0
	for _, slot := range s.slots {
		if slot == nil || !slot.busy() {
			free++
		}
	}
	for range free {
		select {
		case request := <-s.r.Requests:
			admitted = s.admit(request) || admitted
		default:
			return admitted
		}
	}
	return admitted
}

// New slots use the last successful observation or its failure fallback.
// Until retention has observed memory, preserve the fixed per-slot allowance.
func (r *Runner) snapshotLimit() int64 {
	if r.snapshotLimitBytes != 0 {
		return r.snapshotLimitBytes
	}
	return maxPagedOutBytes / int64(max(1, r.parallel))
}

// cacheSlots keeps stable addresses for generation and scoring caches, even
// before a slot has been allocated. A replay uses slot*2 and slot*2+1.
func (s *batchScheduler) cacheSlots() []*prefixCache {
	caches := make([]*prefixCache, 2*len(s.slots))
	for i, slot := range s.slots {
		if slot != nil {
			caches[2*i], caches[2*i+1] = slot.cache, slot.scoreCache
		}
	}
	return caches
}

func (s *batchScheduler) hasPrefixCache() bool {
	for _, slot := range s.slots {
		if slot != nil && (slot.cache != nil || slot.scoreCache != nil) {
			return true
		}
	}
	return false
}
