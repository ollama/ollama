package mlxrunner

// PROBE: teacher-forced greedy decoding. With INK_FORCE_FILE set, each new
// speculation session reads the file's text, tokenizes it, and commits those
// tokens instead of the target's argmax, while recording how many drafts the
// target's own argmax would have accepted on the same text.

import (
	"log/slog"
	"os"
	"sync"
)

var probeForceFile = os.Getenv("INK_FORCE_FILE")

type forceState struct {
	tokens               []int32
	pos                  int
	cycles, accF, accOwn int
	agree, agreeN        int
	disabled, reported   bool
	logged               int
}

var forceStates sync.Map // *speculationSession -> *forceState

func (r *Runner) forceFor(s *speculationSession, current int32) *forceState {
	if probeForceFile == "" {
		return nil
	}
	if v, ok := forceStates.Load(s); ok {
		return v.(*forceState)
	}
	text, err := os.ReadFile(probeForceFile)
	st := &forceState{}
	if err != nil {
		st.disabled = true
	} else {
		st.tokens = r.Tokenizer.Encode(string(text), false)
		if len(st.tokens) > 0 && st.tokens[0] != current {
			// The turn's opening markers are not part of the returned text:
			// the model header the prefill sampled, then the thinking marker.
			prefix := []int32{current}
			if think := r.Tokenizer.Encode("<|content_thinking|>", false); len(think) == 1 {
				prefix = append(prefix, think[0])
			} else {
				slog.Info("force: thinking marker is not one token", "ids", think)
			}
			st.tokens = append(prefix, st.tokens...)
		}
		if len(st.tokens) == 0 || st.tokens[0] != current {
			slog.Info("force: first token differs", "ours", current, "forced", st.tokens[:min(1, len(st.tokens))])
			st.disabled = true
		}
		st.pos = 1
	}
	forceStates.Store(s, st)
	return st
}

// forceRound returns the accepted count and next token to commit, given the
// draft IDs and the target's own accepted count and residual/bonus choice.
func (st *forceState) forceRound(draftIDs []int32, accOwn int, ownNext int32) (int, int32, bool) {
	if st == nil || st.disabled || st.pos >= len(st.tokens) {
		st.report()
		return 0, 0, false
	}
	accF := 0
	for accF < len(draftIDs) && st.pos+accF < len(st.tokens) && draftIDs[accF] == st.tokens[st.pos+accF] {
		accF++
	}
	if st.pos+accF >= len(st.tokens) {
		st.report()
		return 0, 0, false
	}
	own0 := ownNext
	if accOwn > 0 {
		own0 = draftIDs[0]
	}
	st.agreeN++
	if own0 == st.tokens[st.pos] {
		st.agree++
	} else if st.logged < 4 {
		st.logged++
		lo := max(0, st.pos-6)
		slog.Info("force: disagree", "pos", st.pos, "forced", st.tokens[st.pos], "own", own0, "acc_own", accOwn,
			"ctx", st.tokens[lo:st.pos], "next", st.tokens[st.pos:min(len(st.tokens), st.pos+3)])
	}
	st.cycles++
	st.accF += accF
	st.accOwn += accOwn
	next := st.tokens[st.pos+accF]
	st.pos += accF + 1
	return accF, next, true
}

func (st *forceState) report() {
	if st == nil || st.reported || st.disabled || st.cycles == 0 {
		return
	}
	st.reported = true
	slog.Info("force: done", "cycles", st.cycles, "pos", st.pos, "tok_per_cycle_forced", float64(st.cycles+st.accF)/float64(st.cycles),
		"tok_per_cycle_own", float64(st.cycles+st.accOwn)/float64(st.cycles), "agree0", float64(st.agree)/float64(max(1, st.agreeN)))
}
