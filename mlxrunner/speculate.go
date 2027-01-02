package mlxrunner

import (
	"errors"
	"fmt"
	"time"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// draftSession proposes speculative tokens for one request, learning the
// conversation through the committed-stream reports.
type draftSession interface {
	// propose returns up to maxTokens draft tokens with their proposal
	// distributions, or nil to decode this round plainly.
	propose(current *mlx.Array, maxTokens int) *draftCandidates

	// committed reports a run of tokens committed to the target caches:
	// tokens[i] sits at slot position+i and hiddens row i is the target
	// hidden state at that slot. Runs arrive in slot order — prefill
	// chunks, the decode seed, then each round's validated tokens. media is
	// the run's manifest (feature-bearing for items the run overlaps), valid
	// only for the call; a session that defers its forward holds what it
	// keeps. Nil outside prefill.
	committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem)

	// settle completes any open frontier pair with next — the token after
	// the last committed slot — and writes buffered reports through,
	// leveling the draft caches with the target caches.
	settle(next *mlx.Array)

	close()
}

// aheadSession is a draft session that can propose the next round behind the
// verification that decides its context, before the host reads the outcome.
type aheadSession interface {
	// proposeAhead queues the proposal for n drafts and returns the arrays
	// the next round's adoption reads and the draft's arrays, or nils when the
	// next round drafts the usual way. accepted, residual and bonus are the
	// verification's unread outcome.
	proposeAhead(features, accepted, residual, bonus *mlx.Array, position, n int, cut bool) (outcome, drafted []*mlx.Array)
	// holdAhead keeps the proposal past the verification that built it.
	holdAhead()
	// dropAhead discards any unconsumed proposal drafted ahead and closes its scope.
	dropAhead()
	// committedVerified is committed for a lone round, with every row it
	// verified, so the next block can be drafted as one drafted ahead is.
	committedVerified(tokens, features, verified *mlx.Array, position int)
}

// speculation is the persistent speculative-decoding subsystem of a Runner —
// one per cache slot, holding everything that outlives a request: the draft
// model, the target-cache partition, and the depth state learned across
// requests so each request starts at the proven-out depth. Each request opens a
// short-lived speculationSession cursor over it; nothing here is rebuilt per request. A
// nil *speculation means the checkpoint ships no draft head, so every request
// decodes plainly.
type speculation struct {
	r      *Runner
	slotID int
	draft  model.DraftModel

	// targets are the model's cache slots, which speculation snapshots and
	// rolls back; draftKV are the drafter's. Both are built at load and
	// never change.
	targets []cache.Cache
	draftKV []cache.Cache

	// drafter is the persistent half of the drafting machinery; each
	// request's session comes from drafter.open.
	drafter drafter

	// confidenceCut reports whether the target asked for the fixed-depth
	// draft policy's confidence cut (a target whose AdaptiveDraftDepth is
	// false: every verify row costs more than the draft it rejects).
	confidenceCut bool

	// packedVerify reports whether the target's Forward accepts packed
	// batches, so a shared verification forward can carry a different row
	// count per request.
	packedVerify bool

	// depth selects each request's draft length and owns the cost/acceptance
	// models and probe cadence it learns across requests.
	depth *depthController

	// deferRollbacks reports whether a verified round's rollback may run after
	// the next round's proposal: true unless the draft model attends the
	// target's history, whose caches the next proposal would then read before
	// the rollback.
	deferRollbacks bool
}

// targetHistoryDraft is implemented by a draft model that attends over the
// target's history (DraftModel.Forward's targetCaches). Its rounds roll back
// before the next proposal, since the proposal reads the very caches the
// rollback restores.
type targetHistoryDraft interface{ AttendsTargetHistory() bool }

// drafter is the persistent half of a drafting implementation, opening each
// request's drafting session with the request's per-row layout state.
type drafter interface {
	open(layout []any) draftSession

	// draftLimit is the deepest draft this drafter can produce, 0 when nothing
	// bounds it. A depth past it is never measured, so the depth search must
	// not schedule one.
	draftLimit() int
}

// newSpeculation builds the speculative-decoding subsystem for a loaded model,
// or nil when the checkpoint ships no draft head.
func newSpeculation(r *Runner, slotID int, draft model.DraftModel, targets, draftKV []cache.Cache) *speculation {
	if draft == nil {
		return nil
	}
	s := &speculation{r: r, slotID: slotID, draft: draft, targets: targets, draftKV: draftKV, depth: newDepthController(), deferRollbacks: true}
	if td, ok := draft.(targetHistoryDraft); ok && td.AttendsTargetHistory() {
		s.deferRollbacks = false
	}
	if bd, ok := draft.(model.BlockDraft); ok {
		s.drafter = newDFlashDrafter(s, bd)
		if selector, ok := bd.(interface {
			model.BlockSelector
			AdaptiveDraftDepth() bool
		}); ok {
			if selector.AdaptiveDraftDepth() {
				s.depth = newBlockDepthController()
			}
		}
	} else {
		s.drafter = newMTPDrafter(s)
	}
	if t, ok := r.Model.(interface{ AdaptiveDraftDepth() bool }); ok && !t.AdaptiveDraftDepth() {
		s.confidenceCut = true
	}
	if t, ok := r.Model.(interface{ PackedRows() bool }); ok {
		s.packedVerify = t.PackedRows()
	}
	s.depth.drafterLimit = s.drafter.draftLimit()
	return s
}

// speculationSession is the per-request cursor over the persistent speculation:
// it owns the drafter and runs the validate rounds. A nil session is a plain
// decode.
type speculationSession struct {
	spec    *speculation
	drafter draftSession
	enabled bool  // whether this request drafts; false parks (maintain-only)
	limit   int   // current draft length
	layout  []any // the request's per-row layout state, stamped on every target forward
	stats   specStats
	depth   *depthController

	// fixedDepth holds limit for the whole request, bypassing the depth controller.
	fixedDepth         bool
	failedVerification bool

	// Cost sampling: each round's wall time (start to next start, spanning the
	// next emit's sync) is attributed to its draft depth only when the depth
	// matches the previous round's, since batch-shape transitions inflate it.
	lastRoundStart time.Time
	prevDrafts     int
	roundDrafts    int

	// pendingRollback defers the last verified shared round's cache rollback
	// (a lone round commits inline): the next round's proposal runs first, so the rollback rides under the draft's GPU
	// window instead of the round boundary the GPU would otherwise idle
	// through. Nil once drained; at most one plan is outstanding because a
	// session accepts at most one round per scheduler tick.
	pendingRollback *rollbackPlan
}

// rollbackPlan is one verified round's deferred cache rollback: the same
// commitSpeculation call the inline path would run, held until the next round
// is proposed.
type rollbackPlan struct {
	caches     []cache.Cache
	accepted   int
	draftCount int
	before     int
}

// deferRollback schedules (or, for drafts that attend the target's history,
// runs) the verified round's rollback. accepted is the committed prefix;
// draftCount the round's verify rows past before.
func (s *speculationSession) deferRollback(accepted, draftCount, before int) {
	if s.pendingRollback != nil {
		// Two verified rounds without a drain between them cannot happen
		// (every acceptDrafts and every decoder hand-off drains first), but
		// the older rollback runs here rather than being lost.
		s.drainRollback()
	}
	if !s.spec.deferRollbacks {
		commitSpeculation(s.spec.targets, accepted, draftCount, before)
		return
	}
	s.pendingRollback = &rollbackPlan{caches: s.spec.targets, accepted: accepted, draftCount: draftCount, before: before}
}

// drainRollback runs the pending rollback, if any. Every path that builds a
// target forward or hands the slot's caches to a new request must drain
// first: the next verify, a parked plain decode, the decoder's close.
func (s *speculationSession) drainRollback() {
	if s == nil || s.pendingRollback == nil {
		return
	}
	plan := s.pendingRollback
	s.pendingRollback = nil
	commitSpeculation(plan.caches, plan.accepted, plan.draftCount, plan.before)
	// A deferred rollback follows a shared round, whose rows are gathers of
	// the batch's states: own them now, so a request that pauses after this
	// round holds none of its peers' state.
	mlx.AsyncEval(cacheStates(plan.caches)...)
}

// cacheStates returns the caches' state arrays.
func cacheStates(caches []cache.Cache) []*mlx.Array {
	var state []*mlx.Array
	for _, c := range caches {
		if c != nil {
			state = append(state, c.State()...)
		}
	}
	return state
}

// open returns the speculation cursor for this request or nil when the model ships
// no draft head (a nil receiver), which decodes plainly.
func (s *speculation) open(request request, layout []any) *speculationSession {
	if s == nil {
		return nil
	}
	d := s.drafter.open(layout)

	// Logprobs and document requests keep a parked session so draft caches
	// remain level with the target without proposing tokens.
	opts := request.SamplerOpts
	enabled := !request.JSONDocument && !opts.Logprobs && opts.TopLogprobs == 0

	spec := &speculationSession{spec: s, drafter: d, layout: layout, enabled: enabled, depth: s.depth, prevDrafts: -1, roundDrafts: -1}
	if enabled {
		if s.depth.block {
			spec.depth = s.depth.forBlock()
		} else if _, ok := s.draft.(model.BlockSelector); ok {
			spec.limit, spec.fixedDepth = dflash2Depth, true
			return spec
		}
		spec.limit = spec.depth.scheduled
	}
	return spec
}

// beginRound records the previous round's cost sample (its wall time runs to
// this round's start) and starts timing the new one. A session that cannot
// draft records nothing: its parked rounds carry logprobs work that would
// skew the shared depth-0 cost.
func (s *speculationSession) beginRound() {
	if !s.enabled || s.fixedDepth {
		return
	}
	now := time.Now()
	if !s.lastRoundStart.IsZero() && s.roundDrafts >= 0 {
		if s.roundDrafts == s.prevDrafts {
			s.depth.cost.observe(s.roundDrafts, now.Sub(s.lastRoundStart))
		}
		s.prevDrafts = s.roundDrafts
	}
	s.lastRoundStart = now
}

// endRound records a completed round's draft depth, proposal outcome, and the
// controller's next draft length. observed is the leading draft positions the
// acceptance model learns from: the full round, except an accepted EOS holds out
// positions past it (a terminator, not a target rejection).
func (s *speculationSession) endRound(drafted, accepted, observed int) {
	s.roundDrafts = drafted
	s.recordRound(drafted, accepted)
	// A positive depth can produce no drafts when the request has no draft budget
	// left or its drafter is not primed yet. Keep that choice for the next
	// eligible round, including across requests, instead of consuming a probe.
	if !s.enabled || s.fixedDepth || (s.limit > 0 && drafted == 0) {
		return
	}
	if observed > 0 {
		s.depth.acc.observe(observed, accepted)
	}
	s.limit = s.depth.next()
}

// aheadDrafts is how many drafts the round after one of drafts proposes
// whatever it accepts, with remaining output budget before it, or 0 when that
// is not known yet: an adaptive depth moves with the outcome, and a round
// near the budget drafts fewer. The round emits at most drafts+1 tokens and
// the next drafts one below what is left. A request's first round does not
// draft ahead: building the proposal would hold back its first token.
func (s *speculationSession) aheadDrafts(remaining, drafts int) int {
	if !s.fixedDepth || s.stats.iterations == 0 || remaining-drafts-2 < s.limit {
		return 0
	}
	return s.limit
}

func (s *speculationSession) recordRound(drafted, accepted int) {
	s.stats.maxDraft = max(s.stats.maxDraft, drafted)
	s.stats.recordRound(drafted)
	s.stats.iterations++
	s.stats.drafted += drafted
	s.stats.accepted += accepted
}

func (s *speculationSession) committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem) {
	if s == nil {
		return
	}
	s.drafter.committed(tokens, hiddens, position, media)
}

// settle completes the drafter's open frontier pair with next and writes
// buffered reports through to the draft caches.
func (s *speculationSession) settle(next *mlx.Array) {
	if s == nil {
		return
	}
	s.drafter.settle(next)
}

func (s *speculationSession) close() {
	if s == nil {
		return
	}
	s.drafter.close()
}

// speculativeDecoder decodes one speculative round per call: the engine
// forwards the current token (emitted by the previous call, so a token that
// ends generation is never forwarded) fused with the drafter's proposals,
// returning the round's accepted tokens followed by the next token. The seed
// primes current and is never returned. While the engine cannot draft (parked
// at depth zero, or nothing committed to propose from) calls delegate to an
// inner pipelined decoder at plain decode speed.
type speculativeDecoder struct {
	s        *speculationSession
	position int
	current  sampler.Result    // emitted (or the seed), not yet forwarded
	inner    *pipelinedDecoder // pipelines plain tokens while parked; nil while drafting
	grammar  *grammar
	scope    *mlx.Scope // holds current across rounds
}

// A logprobs session keeps its draft cache current using the pipelined decoder.
// Only sessions that can draft observe acceptance or train the depth controller.
func (s *speculationSession) decoder(seed *mlx.Array, position int, grammar *grammar) *speculativeDecoder {
	current := sampler.Result{Token: seed}
	scope := mlx.NewScope()
	scope.Attach(current.Arrays()...)
	return &speculativeDecoder{s: s, position: position, current: current, grammar: grammar, scope: scope}
}

func (st *speculativeDecoder) next(remaining int) ([]sampler.Result, error) {
	// Route: end a parked stretch by emitting the inner sample, draft on a
	// positive length and a primed drafter, else decode parked.
	var results []sampler.Result
	if s := st.s; st.inner != nil && s.limit > 0 {
		var err error
		results, err = st.resume()
		if err != nil {
			return nil, err
		}
	} else {
		s.beginRound()
		var candidates *draftCandidates
		if s.limit > 0 {
			// A round emits the accepted drafts plus one more token (the bonus
			// or residual), so cap the draft one below the remaining budget to
			// land that extra token within it rather than overshooting. At
			// remaining 1 the cap is 0 and the last token decodes plainly.
			candidates = s.drafter.propose(st.current.Token, min(s.limit, remaining-1))
			if s.cutsDrafts() {
				// The fixed-depth block drafter's confidence cut: verification
				// rows cost more than the drafts they reject.
				candidates = cutCandidates(candidates)
			}
			if candidates != nil {
				mlx.AsyncEval(candidates.Arrays()...)
			}
		}
		var accepted, observed int
		var err error
		if candidates == nil {
			results, err = st.park(remaining)
		} else {
			results, accepted, observed, err = st.s.accept(&st.position, st.current, candidates, st.grammar, remaining)
		}
		if err != nil {
			return nil, err
		}
		drafted := 0
		if candidates != nil {
			drafted = candidates.tokens.Dim(1)
		}
		s.endRound(drafted, accepted, observed)
	}

	st.advance(results[len(results)-1])
	return results, nil
}

// advance retires the last returned token as the next call's current, held
// until the next call reads it. Nothing is forced here.
func (st *speculativeDecoder) advance(next sampler.Result) {
	st.scope.Attach(next.Arrays()...)
	st.scope.Discard(st.current.Arrays()...)
	st.current = next
}

// resume ends a parked stretch: the inner decoder's in-flight sample (sampled
// but never forwarded) is exactly the current token a drafting round expects,
// so emit it and let the next call draft from it.
func (st *speculativeDecoder) resume() ([]sampler.Result, error) {
	next, position, err := st.inner.drain()
	if err != nil {
		return nil, err
	}
	st.position = position
	st.inner.close()
	st.inner = nil
	// The drained emission counts as one more plain round, but no round spans
	// this call, so the next beginRound attributes no cost.
	st.s.stats.recordRound(0)
	st.s.stats.iterations++
	st.s.roundDrafts = -1
	return next, nil
}

// park decodes one pipelined plain token while the engine cannot draft. Each
// is a depth-0 round in the controller's accounting, and the inner decoder's
// reports keep the drafter primed and maintained.
func (st *speculativeDecoder) park(remaining int) ([]sampler.Result, error) {
	return st.pipeline().next(remaining)
}

// pipeline parks at the same boundary used by plain single-request decoding.
// A scheduler may advance this decoder together with other requests; next then
// resumes speculative decoding through the existing drain path.
func (st *speculativeDecoder) pipeline() *pipelinedDecoder {
	if st.inner == nil {
		s := st.s
		// A parked stretch decodes plainly over the target caches, so any
		// rollback still pending from the last verified round lands first.
		s.drainRollback()
		st.inner = s.spec.r.pipelinedDecoder(s.spec.slotID, s, s.spec.targets, st.current.Token.ExpandDims(-1), st.position, s.layout, st.grammar)
	}
	return st.inner
}

func (st *speculativeDecoder) batched(result sampler.Result) {
	st.s.drainRollback()
	st.advance(result)
	// Contention is not a sample of this request's isolated drafting cost.
	st.s.lastRoundStart = time.Time{}
	st.s.prevDrafts, st.s.roundDrafts = -1, -1
	st.s.stats.recordRound(0)
	st.s.stats.iterations++
}

// drain surrenders the inner decoder's undelivered sample while parked; a
// drafting decoder has already delivered everything it sampled.
func (st *speculativeDecoder) drain() ([]sampler.Result, int, error) {
	if st.inner != nil {
		return st.inner.drain()
	}
	return nil, st.position, nil
}

func (st *speculativeDecoder) close() {
	if st.inner != nil {
		// Ended while parked: the inner decoder's close settles the drafter
		// with its in-flight sample.
		st.inner.close()
	} else {
		// The final token was emitted but never forwarded; its report settles
		// the drafter level with the caches' resting offset.
		st.s.settle(st.current.Token)
	}
	// The slot's caches go back to the pool (and a completed turn's
	// checkpoint may capture them) with the last round rolled back.
	st.s.drainRollback()
	st.scope.Close()
	st.s.logStats()
}

// draftCandidates is one round's draft tokens and the proposal distribution
// each was sampled from, weighed against the target during acceptance.
type draftCandidates struct {
	tokens *mlx.Array
	dist   sampler.Distribution
	// confidence is the drafter's own probabilities over dist.IDs when the
	// proposal says nothing about them: a greedy proposal is a point mass.
	// The confidence cut reads it in place of dist.Probs.
	confidence *mlx.Array
	// chosen, when set, is chosenProbsGraph built with the proposal, so the
	// cut reads it without another launch.
	chosen *mlx.Array
}

func (c *draftCandidates) Arrays() []*mlx.Array {
	if c == nil {
		return nil
	}
	arrays := append([]*mlx.Array{c.tokens}, c.dist.Arrays()...)
	if c.confidence != nil {
		arrays = append(arrays, c.confidence)
	}
	if c.chosen != nil {
		arrays = append(arrays, c.chosen)
	}
	return arrays
}

// scheduleSpeculation schedules per-token snapshots at offsets
// [before, before+draftCount) on every cache, so the speculative forward
// captures a rollback point before each draft token's write. Caches that
// restore by recomputing (the model declared ReplayRollback) schedule one
// rollback point before the forward instead, and the forward's layer retains
// the rows to recompute from. It returns the subset scheduled by this call
// and cleans up that subset if a later cache rejects its schedule.
func scheduleSpeculation(caches []cache.Cache, before, draftCount int) []cache.Cache {
	offsets := make([]int, draftCount)
	for i := range offsets {
		offsets[i] = before + i
	}
	scheduled := make([]cache.Cache, 0, len(caches))
	ok := false
	defer func() {
		if !ok {
			discardScheduledSnapshots(scheduled)
		}
	}()
	for _, c := range caches {
		if c != nil {
			c.PrepareSnapshots(offsets)
			scheduled = append(scheduled, c)
		}
	}
	ok = true
	return scheduled
}

// commitSpeculation rolls every cache back to before+accepted, keeping only
// the accepted prefix; full acceptance needs no restore. Rollback tries a
// live rewind first (Restore(nil)) and falls back to the captured snapshot.
func commitSpeculation(caches []cache.Cache, accepted, draftCount, before int) {
	target := before + accepted
	taken := 0
	completed := false
	defer func() {
		if !completed && taken < len(caches) {
			discardScheduledSnapshots(caches[taken:])
		}
	}()
	for i, c := range caches {
		if c == nil {
			taken = i + 1
			continue
		}
		snaps := c.TakeSnapshots()
		taken = i + 1
		commitCacheSpeculation(c, snaps, accepted, draftCount, target)
	}
	completed = true
}

func commitCacheSpeculation(c cache.Cache, snaps []cache.Snapshot, accepted, draftCount, target int) {
	defer func() {
		for _, s := range snaps {
			if s != nil {
				closeIgnoringPanic(s.Close)
			}
		}
	}()
	if accepted < draftCount {
		// Close the snapshots we won't restore from before restoring: a
		// snapshot restore on a wrapped RotatingKVCache copies out every
		// outstanding lazy snapshot before it rebuilds the buffer, so
		// dropping the unused ones first stops that copy-out from
		// materializing snapshots we are about to discard anyway.
		for i, s := range snaps {
			if s != nil && i != accepted {
				snaps[i] = nil
				s.Close()
			}
		}
		if !c.Restore(nil, target) && !c.Restore(snaps[accepted], target) {
			panic(fmt.Sprintf("speculation: cache restore to %d failed", target))
		}
	}
	for i, s := range snaps {
		if s != nil {
			snaps[i] = nil
			s.Close()
		}
	}
}

// closeIgnoringPanic runs closeFn while unwinding a failure so a secondary
// close error cannot replace the original panic.
func closeIgnoringPanic(closeFn func()) {
	defer func() { _ = recover() }()
	closeFn()
}

// discardScheduledSnapshots drops any unconsumed speculative snapshot schedule
// and closes captured snapshot handles without touching live cache state.
func discardScheduledSnapshots(caches []cache.Cache) {
	for _, c := range caches {
		if c == nil {
			continue
		}
		var snaps []cache.Snapshot
		taken := false
		for range 2 {
			closeIgnoringPanic(func() {
				snaps = c.TakeSnapshots()
				taken = true
			})
			if taken {
				break
			}
		}
		for _, snapshot := range snaps {
			if snapshot != nil {
				closeIgnoringPanic(snapshot.Close)
			}
		}
	}
}

// accept accepts the longest draft prefix that survives rejection sampling,
// returning the accepted drafts followed by the target's own next token
// (residual at a rejection, bonus past a full run), except an accepted EOS
// ends the run with no continuation. observed is the leading positions the
// acceptance model learns from, capped at the EOS (a terminator, not a target
// rejection). NumPredict is the decode loop's to enforce, so a token past the
// budget is left for decode to drop, not cut here. remaining is the output
// budget before the round.
func (s *speculationSession) accept(position *int, current sampler.Result, candidates *draftCandidates, g *grammar, remaining int) (results []sampler.Result, accepted, observed int, err error) {
	out := s.spec.r.acceptDrafts([]draftRound{{s, position, current, candidates, g}}, remaining)[0]
	return out.results, out.accepted, out.observed, out.err
}

// draftRound keeps verification state attached to the request that owns it.
// Equal-length rounds can share the target forward without sharing acceptance,
// sampling history, or rollback positions.
type draftRound struct {
	s          *speculationSession
	position   *int
	current    sampler.Result
	candidates *draftCandidates
	grammar    *grammar
}

type draftOutcome struct {
	results            []sampler.Result
	accepted, observed int
	err                error
}

// raggedVerify reports whether these rounds share one packed verification
// forward with different row counts: every round verifies packed and at least
// two row counts differ. Other rounds keep the equal-length forward, whose
// rows all carry the widest round's count.
func raggedVerify(rounds []draftRound) bool {
	if len(rounds) < 2 {
		return false
	}
	distinct := false
	for _, round := range rounds {
		if !round.s.verifiesPacked() {
			return false
		}
		if round.candidates.tokens.Dim(1) != rounds[0].candidates.tokens.Dim(1) {
			distinct = true
		}
	}
	return distinct
}

// remaining is the output budget of a request decoding alone, which may draft
// its next block behind the verification, and 0 with company: the scheduler
// drafts the requests together.
func (r *Runner) acceptDrafts(rounds []draftRound, remaining int) []draftOutcome {
	outcomes := make([]draftOutcome, len(rounds))
	if len(rounds) == 0 {
		return outcomes
	}
	var replay *cache.SpeculativeBatch
	completed := false
	var ahead aheadSession
	scheduled := make([][]cache.Cache, len(rounds))
	defer func() {
		if completed {
			return
		}
		// A panic left this verification round incomplete, and the runner
		// re-panics: close any replay state, discard any held ahead proposal,
		// abort any DFlash session state, invalidate every round, discard any
		// undrained rollback schedules, and discard only schedules prepared by
		// this call.
		if replay != nil {
			closeIgnoringPanic(replay.Close)
		}
		if ahead != nil {
			closeIgnoringPanic(ahead.dropAhead)
		}
		for _, round := range rounds {
			if a, ok := round.s.drafter.(interface{ abort() }); ok {
				closeIgnoringPanic(a.abort)
			}
			round.s.failedVerification = true
			if plan := round.s.pendingRollback; plan != nil {
				round.s.pendingRollback = nil
				discardScheduledSnapshots(plan.caches)
			}
		}
		for _, caches := range scheduled {
			discardScheduledSnapshots(caches)
		}
	}()
	// The verify forward builds over the caches the last round's deferred
	// rollback restores; the scheduler drains earlier so this is a no-op, but
	// every other entry (a resumed request's first round) still finds it here.
	for _, round := range rounds {
		round.s.drainRollback()
	}
	packed := raggedVerify(rounds)
	// A shared round verifies several requests in one forward; a lone round
	// keeps the plain inline rollback, which costs it less than deferring.
	shared := len(rounds) > 1
	draftCount := rounds[0].candidates.tokens.Dim(1)
	owners := make([][]cache.Cache, len(rounds))
	ids := make([]*mlx.Array, len(rounds))
	offsets, lengths := make([]int32, len(rounds)), make([]int32, len(rounds))
	var layout []any
	for i, round := range rounds {
		if !packed && round.candidates.tokens.Dim(1) != draftCount {
			for j := range outcomes {
				outcomes[j].err = fmt.Errorf("speculation: verification rows have different lengths")
			}
			completed = true
			return outcomes
		}
		owners[i] = round.s.spec.targets
		ids[i] = round.current.Token.ExpandDims(-1).Concatenate(1, round.candidates.tokens)
		offsets[i], lengths[i] = int32(*round.position), int32(round.candidates.tokens.Dim(1)+1)
		if len(round.s.layout) > 0 {
			if layout == nil {
				layout = make([]any, len(rounds))
			}
			layout[i] = round.s.layout[0]
		}
	}
	layers, err := cache.Batch(owners)
	if err != nil {
		for i := range outcomes {
			outcomes[i].err = err
		}
		completed = true
		return outcomes
	}

	// A shared verification round defers its recurrent inputs and resolves
	// them once acceptance picks each row's rollback boundary: the scan runs
	// unsegmented and a rolled-back row recomputes instead of capturing
	// per-token states. Short drafts keep the cheaper direct captures.
	deepest := 0
	for _, round := range rounds {
		deepest = max(deepest, round.candidates.tokens.Dim(1))
	}
	if deepest > 2 {
		replay = cache.NewSpeculativeBatch(layers)
	}
	if replay != nil {
		layers = replay.Layers
	}
	for i, round := range rounds {
		scheduled[i] = scheduleSpeculation(round.s.spec.targets, int(offsets[i])+1, int(lengths[i])-1)
	}

	type verification struct {
		acceptedMask, residualTokens, bonusToken *mlx.Array
		draftIDs                                 []int32
		constrained                              bool
		keep                                     int
		commitIDs                                []int32
		nextID                                   int32
		done                                     bool
	}
	verified := make([]verification, len(rounds))
	var auxHiddenSeq *mlx.Array
	var retainedFeatures []*mlx.Array
	var input *mlx.Array
	if packed {
		// One forward over the concatenated rows: each request contributes its
		// own (keep + 1) rows, so the round costs their sum instead of the
		// request count times the widest round.
		input = mlx.Concatenate(ids, 1)
	} else {
		input = mlx.Concatenate(ids, 0)
	}
	forward := &batch.Batch{InputIDs: input, SeqOffsets: offsets, SeqQueryLens: lengths, Layout: layout}
	// verifyArrays counts the leading arrays the acceptance reads when a
	// proposal drafted behind them follows; ahead is its session.
	verifyArrays := -1
	evaluated := mlx.ScopedArrays(func() []*mlx.Array {
		hidden, aux := r.Model.Forward(forward, layers)
		auxHiddenSeq = aux
		constrained, slots := false, make([]int, len(rounds))
		for i, round := range rounds {
			constrained = constrained || round.grammar.constraining()
			slots[i] = round.s.spec.slotID
		}
		logits := r.shortListUnembed(hidden, constrained, slots...)
		arrays := []*mlx.Array{aux}
		for i, round := range rounds {
			v := &verified[i]
			v.draftIDs = round.candidates.tokens.Ints()
			v.constrained = round.grammar.constraining()
			var rowLogits *mlx.Array
			if packed {
				// A packed forward concatenates the rows, so request i's logits are its own segment.
				rowLogits = forward.RowSlice(logits, i, 1)
			} else {
				rowLogits = logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			}
			if v.constrained {
				var errs []error
				rowLogits, errs = r.grammarEngine.mask([]*grammar{round.grammar}, rowLogits, [][]int32{v.draftIDs})
				if outcomes[i].err = errors.Join(errs...); outcomes[i].err != nil {
					continue
				}
			}
			slot := round.s.spec.slotID
			targetDist := r.Sampler.Distribution(slot, rowLogits, round.candidates.tokens)
			draftDist := round.candidates.dist
			drafts := len(v.draftIDs)
			v.acceptedMask = r.sampleAcceptedMask(slot, targetDist.SliceRows(0, drafts), draftDist, round.candidates.tokens)
			v.residualTokens = r.Sampler.SampleDistribution(slot, targetDist.SliceRows(0, drafts).ResidualAgainst(draftDist))
			v.bonusToken = r.sampleTokenAt(slot, targetDist, drafts)
			arrays = append(arrays, v.acceptedMask, v.residualTokens, v.bonusToken)
		}
		// A shared round's deferred recurrent end states are part of the
		// forward's graph but not of its outputs. Evaluating them in this
		// scope's one eval walks their tape while the GPU still has the queued
		// chunks to run, rather than with the GPU drained at the round
		// boundary. A lone round commits inline and leaves them to its next
		// forward, which is cheaper than evaluating them here.
		if shared {
			arrays = append(arrays, replay.State()...)
		}
		// A request decoding alone drafts its next block behind the
		// verification, on the accepted count the host has not read yet, when
		// the next round's draft count does not hang on it. The host waits
		// only for the acceptance; the GPU runs the proposal meanwhile.
		s := rounds[0].s
		n := s.aheadDrafts(remaining, draftCount)
		if d, ok := s.drafter.(aheadSession); ok && n > 0 && !shared && !packed && !verified[0].constrained && outcomes[0].err == nil {
			mlx.AsyncEval(arrays...)
			v := &verified[0]
			if outcome, drafted := d.proposeAhead(aux, v.acceptedMask, v.residualTokens, v.bonusToken, int(offsets[0]), n, s.cutsDrafts()); len(drafted) > 0 {
				ahead = d
				mlx.AsyncEval(drafted...)
				arrays = append(arrays, outcome...)
				verifyArrays = len(arrays)
				arrays = append(arrays, drafted...)
			}
		}
		return arrays
	})
	if verifyArrays >= 0 {
		mlx.Eval(evaluated[:verifyArrays]...)
		ahead.holdAhead()
	} else {
		mlx.Eval(evaluated...)
	}

	for i, round := range rounds {
		out, v := &outcomes[i], &verified[i]
		if out.err != nil {
			continue
		}
		drafts := len(v.draftIDs)
		for _, ok := range v.acceptedMask.Ints() {
			if ok == 0 {
				break
			}
			out.accepted++
		}
		if out.accepted > drafts {
			out.err = fmt.Errorf("speculation validation accepted %d tokens for %d draft tokens", out.accepted, drafts)
			continue
		}
		out.observed = drafts
		commitIDs := make([]int32, 0, out.accepted+1)
		keep := out.accepted
		done := false
		for j, id := range v.draftIDs[:out.accepted] {
			commitIDs = append(commitIDs, id)
			if r.Tokenizer.IsEOS(id) {
				done = true
				out.accepted, out.observed = j+1, j+1
				// The terminating token is emitted but not part of the reusable cache.
				keep = j
				break
			}
		}
		var nextID int32
		if !done {
			if out.accepted < drafts {
				nextID = v.residualTokens.Ints()[out.accepted]
			} else {
				nextID = v.bonusToken.Int()
			}
			commitIDs = append(commitIDs, nextID)
		}
		if v.constrained {
			for _, id := range commitIDs {
				if out.err = errors.Join(r.grammarEngine.accept([]*grammar{round.grammar}, []int32{id})...); out.err != nil {
					break
				}
			}
			if out.err != nil {
				continue
			}
		}
		v.keep, v.commitIDs, v.nextID, v.done = keep, commitIDs, nextID, done
	}
	selectedOffsets := make([]int, len(rounds))
	for i, v := range verified {
		selectedOffsets[i] = int(offsets[i]) + 1 + v.keep
	}
	replay.Resolve(selectedOffsets)
	for i, round := range rounds {
		out, v := &outcomes[i], &verified[i]
		if out.err != nil {
			if i == 0 && ahead != nil {
				ahead.dropAhead()
				ahead = nil
			}
			round.s.failedVerification = true
			round.s.deferRollback(0, int(lengths[i])-1, int(offsets[i])+1)
			continue
		}
		keep, commitIDs, nextID, done := v.keep, v.commitIDs, v.nextID, v.done
		before := int(offsets[i])
		drafts := len(v.draftIDs)
		if shared {
			round.s.deferRollback(keep, drafts, before+1)
		} else {
			// A lone round's rollback is cheaper inline: deferring it forces the
			// retained inputs and resolved states into eager evals at the round
			// boundary instead of riding inside the next verify forward.
			commitSpeculation(round.s.spec.targets, keep, drafts, before+1)
		}
		*round.position = before + 1 + keep
		runIDs := append([]int32{round.current.Token.Int()}, commitIDs[:keep]...)
		var features *mlx.Array
		if packed {
			// A packed forward concatenates the rows, so request i's features are its own segment.
			features = forward.RowSlice(auxHiddenSeq, i, 1).Slice(mlx.Slice(), mlx.Slice(0, len(runIDs)), mlx.Slice())
		} else {
			features = auxHiddenSeq.Slice(mlx.Slice(), mlx.Slice(0, len(runIDs)), mlx.Slice())
		}
		if shared {
			// Draft sessions retain these features between rounds. Own the row
			// so a paused request cannot keep its peers' feature buffer alive.
			row := i
			if packed {
				row = 0
			}
			features = features.TakeAxis(mlx.FromValues([]int32{int32(row)}, 1), 0)
			retainedFeatures = append(retainedFeatures, features)
		}
		tokens := mlx.FromValues(runIDs, 1, len(runIDs))
		if d, ok := round.s.drafter.(aheadSession); ok && round.s.fixedDepth && !shared && !packed {
			d.committedVerified(tokens, features, auxHiddenSeq, before)
		} else {
			round.s.drafter.committed(tokens, features, before, nil)
		}
		out.results = draftResults(v.draftIDs[:out.accepted])
		if !done {
			out.results = append(out.results, sampler.Result{Token: mlx.FromValues([]int32{nextID}, 1)})
		}
		r.Sampler.Commit(round.s.spec.slotID, commitIDs)
	}
	if shared {
		// Materialize the owned feature rows and the resolved cache states
		// before a reader can pause; the replayed states are new graphs the
		// resolve just built, and the scope's eval only walked the inputs.
		// A deferred rollback materializes its rows when it drains, after its
		// captured snapshots are spent; evaluating them here would compute
		// every snapshot the rollback discards.
		state := append(retainedFeatures, replay.State()...)
		for _, round := range rounds {
			if round.s.pendingRollback == nil {
				state = append(state, cacheStates(round.s.spec.targets)...)
			}
		}
		mlx.AsyncEval(state...)
	}
	if replay != nil {
		rb := replay
		replay = nil
		rb.Close()
	}
	completed = true
	return outcomes
}

func (r *Runner) sampleAcceptedMask(slotID int, targetDist, draftDist sampler.Distribution, draftTokens *mlx.Array) *mlx.Array {
	p := targetDist.Prob(draftTokens)
	q := draftDist.Prob(draftTokens)
	acceptP := mlx.Minimum(p.Divide(q), mlx.FromValue(float32(1)))
	return r.Sampler.Bernoulli(slotID, acceptP).AsType(mlx.DTypeInt32)
}

func (r *Runner) sampleTokenAt(slotID int, dist sampler.Distribution, index int) *mlx.Array {
	return r.Sampler.SampleDistribution(slotID, dist.SliceRows(index, index+1))
}

// draftResults wraps accepted draft ids as sampler results; drafts carry no
// logprobs, so only the token id is set.
func draftResults(ids []int32) []sampler.Result {
	results := make([]sampler.Result, len(ids))
	for i, id := range ids {
		results[i] = sampler.Result{Token: mlx.FromValues([]int32{id}, 1)}
	}
	return results
}
