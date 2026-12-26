package mlxrunner

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// A Metal watchdog failure.
var watchdogFailure = &mlx.CommandBufferError{Message: "[METAL] Command buffer execution failed: Impacting Interactivity " +
	"(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)."}

// poisonToken makes prefill fail. Token 7 is EOS in the fake vocabulary.
const poisonToken = 6

// failingPrefillModel panics with the watchdog error after writing its caches.
type failingPrefillModel struct{ schedulingModel }

func (m *failingPrefillModel) Forward(b *batch.Batch, cs []cache.Layer) (*mlx.Array, *mlx.Array) {
	hidden, aux := m.schedulingModel.Forward(b, cs)
	if slices.Contains(b.InputIDs.Ints(), poisonToken) {
		panic(watchdogFailure)
	}
	return hidden, aux
}

func newFailureTestRunner(t *mlxtest.T, parallel int) (*Runner, *batchScheduler) {
	tok := newTestTokenizer(t, []int32{7})
	m := &failingPrefillModel{schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}}
	r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: parallel}
	return r, &batchScheduler{r: r, slots: make([]*batchSlot, parallel)}
}

func newFailureTestRequest(numPredict int, tokens ...int32) request {
	return request{
		Ctx:               context.Background(),
		Tokens:            tokens,
		Responses:         make(chan CompletionResponse, 64),
		CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: numPredict}},
	}
}

// round runs one scheduler step the way runBatchRequests does.
func round(s *batchScheduler, pending queuedRequest) {
	mlx.Scoped(func() {
		defer s.recoverInterruptedGPU()
		if pending != nil {
			s.admit(pending)
		}
		s.step()
	})
}

// finalResponse drains a closed response channel, failing if it stays open.
func finalResponse(t *mlxtest.T, label string, ch chan CompletionResponse) CompletionResponse {
	t.Helper()
	var last CompletionResponse
	for {
		select {
		case response, ok := <-ch:
			if !ok {
				return last
			}
			last = response
		default:
			t.Fatalf("%s left hanging", label)
		}
	}
}

// failRound panics with v inside a scheduler round.
func failRound(s *batchScheduler, v any) {
	mlx.Scoped(func() {
		defer s.recoverInterruptedGPU()
		panic(v)
	})
}

func requireGPUFailure(t *mlxtest.T, label string, response CompletionResponse) {
	t.Helper()
	if response.Error == nil || !strings.Contains(response.Error.Error(), "GPU execution was interrupted") ||
		!strings.Contains(response.Error.Error(), "Impacting Interactivity") {
		t.Fatalf("%s final response = %+v, want the GPU failure", label, response)
	}
}

func TestCommandBufferFailureFailsInFlightWork(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, s := newFailureTestRunner(t, 3)
		defer r.Sampler.Free()
		defer func() {
			for _, slot := range s.slots {
				if slot != nil {
					slot.cache.close()
				}
			}
		}()

		// Leave two idle slots with saved prefixes and one decoding.
		first := newFailureTestRequest(1, 1, 2, 3)
		decoding := newFailureTestRequest(1000, 4, 5)
		second := newFailureTestRequest(1, 3, 2, 1)
		mlx.Scoped(func() {
			for _, req := range []request{first, decoding, second} {
				s.admit(req)
			}
		})
		for range 8 {
			round(s, nil)
		}
		for _, req := range []request{first, second} {
			if final := finalResponse(t, "short request", req.Responses); !final.Done || final.Error != nil {
				t.Fatalf("short request = %+v", final)
			}
		}
		if s.slots[1].request == nil || s.slots[1].request.decoder == nil {
			t.Fatal("long request is not decoding")
		}
		idle := s.slots[2].cache
		if len(idle.root.children) == 0 {
			t.Fatal("short request saved no prefix")
		}

		// The first idle slot takes the request whose prefill fails.
		failing := newFailureTestRequest(10, 2, poisonToken, 4)
		round(s, failing)
		if s.admitting != nil {
			t.Fatal("admission left pending")
		}
		for range 4 {
			round(s, nil)
		}

		requireGPUFailure(t, "failing request", finalResponse(t, "failing request", failing.Responses))
		requireGPUFailure(t, "decoding request", finalResponse(t, "decoding request", decoding.Responses))
		if idle.root != nil {
			t.Fatal("idle slot's saved prefix survived the failure")
		}
		for i, slot := range s.slots {
			if slot.busy() || slot.cache != nil {
				t.Fatalf("slot %d kept state after the failure: busy %t, cache %v", i, slot.busy(), slot.cache)
			}
		}

		// The runner keeps serving, including on the slots that failed.
		for i := range 3 {
			next := newFailureTestRequest(2, int32(2+i), 4)
			round(s, next)
			for range 8 {
				round(s, nil)
			}
			if final := finalResponse(t, "request after the failure", next.Responses); !final.Done || final.Error != nil || final.EvalCount != 2 {
				t.Fatalf("request %d after the failure = %+v", i, final)
			}
		}
	})
}

func TestCommandBufferFailureDropsPendingDrafts(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		_, s := newFailureTestRunner(t, 1)
		scope := mlx.NewScope()
		scope.Attach(mlx.Zeros(mlx.DTypeFloat32, 2))
		s.pending = []specGroup{{scope: scope}}

		failRound(s, watchdogFailure)

		if s.pending != nil {
			t.Fatal("pending speculative rounds survived the failure")
		}
	})
}

type closingSpeech struct{ closed bool }

func (s *closingSpeech) Close() { s.closed = true }

func TestCommandBufferFailureFailsEvaluationAndSpeech(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, s := newFailureTestRunner(t, 3)
		defer r.Sampler.Free()
		evaluation := &evaluationRequest{done: make(chan error, 1)}
		state := &closingSpeech{}
		speech := &speechRequest{state: state, done: make(chan error, 1)}
		s.slots[0] = &batchSlot{id: 0, evaluation: &activeEvaluation{request: evaluation, state: &evaluationState{}}}
		s.slots[1] = &batchSlot{id: 1, speech: speech}
		failRound(s, watchdogFailure)
		for label, done := range map[string]chan error{"evaluation": evaluation.done, "speech": speech.done} {
			select {
			case err := <-done:
				var failure *mlx.CommandBufferError
				if !errors.As(err, &failure) {
					t.Fatalf("%s error = %v, want the GPU failure", label, err)
				}
			default:
				t.Fatalf("%s left hanging", label)
			}
		}
		if !state.closed {
			t.Fatal("speech state not closed")
		}
		for i, slot := range s.slots {
			if slot != nil && slot.busy() {
				t.Fatalf("slot %d still busy", i)
			}
		}
	})
}

func TestCommandBufferFailureAbortsCheckpointWrite(t *testing.T) {
	root := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, s := newFailureTestRunner(t, 1)
		defer r.Sampler.Free()
		p := testRunnerCheckpoints(root)
		defer p.close()
		r.checkpoints = p
		var d *checkpointCache
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			score := c.beginScore([]int32{1, 2, 3}, nil)
			checkpointTestFeed(c.caches, score.remaining)
			score.close()
			s.slots[0] = &batchSlot{id: 0, cache: c}
			d = p.open(c)
			if err := d.start(c, c.activePath[len(c.activePath)-1], nil); err != nil {
				t.Fatal(err)
			}
			p.pending = append(p.pending, &pendingCheckpoint{store: d, cache: c, epoch: c.epoch})
		})
		failRound(s, watchdogFailure)
		if d.job != nil || len(p.pending) != 0 {
			t.Fatalf("checkpoint work survived the failure: job %v, pending %d", d.job, len(p.pending))
		}
		if s.slots[0].cache != nil {
			t.Fatal("slot cache survived the failure")
		}
		entries, err := os.ReadDir(d.store.dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, entry := range entries {
			if entry.Name() != ".active" {
				t.Fatalf("abandoned checkpoint left %q", entry.Name())
			}
		}
	})
}

// A request interrupted mid-admission is answered exactly once.
func TestCommandBufferFailureDuringAdmission(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, s := newFailureTestRunner(t, 1)
		defer r.Sampler.Free()
		pending := newFailureTestRequest(1, 1, 2)
		s.admitting = pending
		failRound(s, watchdogFailure)
		requireGPUFailure(t, "unowned request", finalResponse(t, "unowned request", pending.Responses))

		owned := &evaluationRequest{done: make(chan error, 2)}
		s.slots[0] = &batchSlot{id: 0, evaluation: &activeEvaluation{request: owned, state: &evaluationState{}}}
		s.admitting = owned
		failRound(s, watchdogFailure)
		if len(owned.done) != 1 {
			t.Fatalf("owned evaluation answered %d times, want 1", len(owned.done))
		}
		if s.admitting != nil {
			t.Fatal("admission still pending after the failure")
		}
	})
}

func TestOnlyInterruptionsAreRecovered(t *testing.T) {
	failure := func(code string) *mlx.CommandBufferError {
		return &mlx.CommandBufferError{Message: "[METAL] Command buffer execution failed: (kIOGPUCommandBufferCallbackError" + code + ")."}
	}
	for _, tt := range []struct {
		panic     any
		recovered bool
	}{
		{watchdogFailure, true},
		{failure("Timeout"), true},
		{failure("InnocentVictim"), true},
		{failure("PageFault"), false},
		{failure("OutOfMemory"), false},
		{errors.New("mlx: [metal::malloc] Resource limit exceeded"), false},
		{"forward failed", false},
	} {
		mlxtest.Run(t, func(t *mlxtest.T) {
			r, s := newFailureTestRunner(t, 1)
			defer r.Sampler.Free()
			var escaped any
			func() {
				defer func() { escaped = recover() }()
				failRound(s, tt.panic)
			}()
			if recovered := escaped == nil; recovered != tt.recovered {
				t.Fatalf("%v: recovered %t, want %t", tt.panic, recovered, tt.recovered)
			}
			if escaped != nil && escaped != tt.panic {
				t.Fatalf("%v: panic changed to %v", tt.panic, escaped)
			}
		})
	}
}

func TestRunBatchRequestsSurvivesCommandBufferFailure(t *testing.T) {
	worker := mlxtest.Worker(t)
	var r *Runner
	mlxtest.Run(t, func(t *mlxtest.T) {
		r, _ = newFailureTestRunner(t, 1)
	})
	r.Requests = make(chan queuedRequest)
	r.mlxThread = worker
	defer func() {
		_ = worker.Do(context.Background(), func() error { r.Sampler.Free(); return nil })
	}()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- r.runBatchRequests(ctx, ctx.Done()) }()

	run := func(req request) CompletionResponse {
		select {
		case r.Requests <- req:
		case err := <-done:
			t.Fatalf("scheduler exited: %v", err)
		case <-ctx.Done():
			t.Fatal("scheduler did not accept the request")
		}
		var last CompletionResponse
		for {
			select {
			case response, ok := <-req.Responses:
				if !ok {
					return last
				}
				last = response
			case err := <-done:
				t.Fatalf("scheduler exited: %v", err)
			case <-ctx.Done():
				t.Fatal("request did not finish")
			}
		}
	}

	if final := run(newFailureTestRequest(10, 1, poisonToken, 3)); final.Error == nil ||
		!strings.Contains(final.Error.Error(), "GPU execution was interrupted") {
		t.Fatalf("failing request = %+v, want the GPU failure", final)
	}
	if final := run(newFailureTestRequest(2, 4, 5)); !final.Done || final.Error != nil || final.EvalCount != 2 {
		t.Fatalf("request after the failure = %+v", final)
	}
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("scheduler exit = %v", err)
	}
}

func TestDrainAfterFailure(t *testing.T) {
	attempts := 0
	failTimes := func(n int) func() {
		attempts = 0
		return func() {
			attempts++
			if attempts <= n {
				panic(watchdogFailure)
			}
		}
	}

	if err := drainAfterFailure(failTimes(3)); err != nil || attempts != 4 {
		t.Fatalf("drain after 3 failures: err %v, attempts %d", err, attempts)
	}
	if err := drainAfterFailure(failTimes(100)); !errors.Is(err, watchdogFailure) {
		t.Fatalf("drain that never succeeds: err %v, want %v", err, watchdogFailure)
	}

	defer func() {
		if v := recover(); v != "boom" {
			t.Fatalf("other panic = %v, want it re-raised", v)
		}
	}()
	drainAfterFailure(func() { panic("boom") })
}
