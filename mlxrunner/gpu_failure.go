package mlxrunner

import (
	"errors"
	"fmt"
	"log/slog"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// interrupted reports whether v is a command buffer that macOS stopped: the
// watchdog, a timeout, or another buffer's recovery. Other failures may have
// corrupted memory and still crash the runner.
func interrupted(v any) (*mlx.CommandBufferError, bool) {
	var failure *mlx.CommandBufferError
	if err, ok := v.(error); !ok || !errors.As(err, &failure) {
		return nil, false
	}
	for _, code := range []string{"ImpactingInteractivity", "Timeout", "InnocentVictim"} {
		if strings.Contains(failure.Message, "kIOGPUCommandBufferCallbackError"+code) {
			return failure, true
		}
	}
	return nil, false
}

// recoverInterruptedGPU fails the work in flight and keeps the runner serving.
// The scheduler round must defer it directly.
func (s *batchScheduler) recoverInterruptedGPU() {
	v := recover()
	if v == nil {
		return
	}
	failure, ok := interrupted(v)
	if !ok {
		panic(v)
	}
	slog.Error("GPU work interrupted; failing in-flight requests", "error", failure)
	s.abandon(fmt.Errorf("GPU execution was interrupted (very long prompts can exceed the macOS GPU time limit): %w", failure))
}

// abandon fails all work in flight and drops every cache, since MLX doesn't
// say which arrays the failed buffer wrote.
func (s *batchScheduler) abandon(err error) {
	if mlx.MetalIsAvailable() {
		if syncErr := drainAfterFailure(mlx.DefaultStream().Synchronize); syncErr != nil {
			panic(fmt.Errorf("GPU did not recover after an interruption: %w", syncErr))
		}
	}
	rejectPending := s.admitting != nil && !s.owns(s.admitting)
	s.r.checkpoints.abandon()
	mlx.Scoped(func() {
		for i, slot := range s.slots {
			if slot != nil {
				s.slots[i] = s.abandonSlot(slot, err)
			}
		}
		if rejectPending {
			s.admitting.reject(err)
		}
	})
	for _, g := range s.pending {
		g.scope.Close()
	}
	s.pending = nil
	s.admitting = nil
	s.drafting.reset()
}

// drainAfterFailure waits out buffers committed after the failed one, which
// may fail too. It returns the last failure if they never drain.
func drainAfterFailure(sync func()) error {
	var err error
	for range 8 {
		if err = synchronize(sync); err == nil {
			return nil
		}
	}
	return err
}

// synchronize runs sync, returning an interruption as an error.
func synchronize(sync func()) (err error) {
	defer func() {
		if v := recover(); v != nil {
			failure, ok := interrupted(v)
			if !ok {
				panic(v)
			}
			err = failure
		}
	}()
	sync()
	return nil
}

// owns reports whether admission reached a slot before the failure.
func (s *batchScheduler) owns(pending queuedRequest) bool {
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		switch p := pending.(type) {
		case request:
			if slot.request != nil && slot.request.request.Responses == p.Responses {
				return true
			}
		case *evaluationRequest:
			if slot.evaluation != nil && slot.evaluation.request == p {
				return true
			}
		case *speechRequest:
			if slot.speech == p {
				return true
			}
		}
	}
	return false
}

// abandonSlot answers the slot's work and returns an empty slot. A failure
// mid-finish can leave things already closed, so cleanup errors are logged.
func (s *batchScheduler) abandonSlot(slot *batchSlot, err error) *batchSlot {
	release := func(fn func()) {
		defer func() {
			if v := recover(); v != nil {
				slog.Warn("cleanup after GPU failure", "slot", slot.id, "error", v)
			}
		}()
		fn()
	}
	if req := slot.request; req != nil && !req.finished {
		release(func() { req.restore.close(false) })
		req.restore = nil
		if req.decoder != nil {
			release(req.decoder.discard)
		}
		release(req.spec.discard)
		release(func() { s.r.Sampler.Remove(slot.id) })
		release(req.media.close)
		release(req.request.Grammar.close)
		if req.grounding != nil {
			release(req.grounding.Close)
		}
		req.finished = true
		req.responses = append(req.responses, CompletionResponse{Error: completionStatusError(err)})
	}
	if p := slot.evaluation; p != nil {
		release(func() { p.state.restore.close(false) })
		release(p.state.media.close)
		p.request.done <- err
	}
	if p := slot.speech; p != nil {
		release(p.state.Close)
		p.done <- err
	}
	release(slot.cache.close)
	release(slot.scoreCache.close)
	// Keep a request whose responses are still draining.
	return &batchSlot{id: slot.id, request: slot.request}
}
