package mlxrunner

import (
	"fmt"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/lora"
)

type adapterModel interface {
	AdapterLayout() lora.Layout
	WithAdapter(map[string]*lora.Factors) model.Model
}

// Idle slots retain the factors as long as they can reuse an adapted prefix.
type adapterView struct {
	ref     manifest.AdapterRef
	runner  *Runner
	weights *mlx.Scope
	slots   int
}

func (slot *batchSlot) runner(base *Runner) *Runner {
	if slot != nil && slot.adapter != nil {
		return slot.adapter.runner
	}
	return base
}

func (slot *batchSlot) adapterRef() manifest.AdapterRef {
	if slot != nil && slot.adapter != nil {
		return slot.adapter.ref
	}
	return manifest.AdapterRef{}
}

func requestAdapter(req queuedRequest) manifest.AdapterRef {
	switch req := req.(type) {
	case request:
		return req.Adapter
	case *evaluationRequest:
		return req.adapter
	default:
		return manifest.AdapterRef{}
	}
}

func (slot *batchSlot) releaseAdapter(checkpoints *runnerCheckpoints) {
	if view := slot.adapter; view != nil {
		view.slots--
		if view.slots == 0 {
			checkpoints.closeAdapter(view.ref)
			view.weights.Close()
		}
		slot.adapter = nil
	}
}

func (s *batchScheduler) findAdapter(ref manifest.AdapterRef) *adapterView {
	for _, slot := range s.slots {
		if slot != nil && slot.adapter != nil && slot.adapter.ref == ref {
			return slot.adapter
		}
	}
	return nil
}

// Validate before evicting the old prefix, then make room before loading the factors.
func (s *batchScheduler) prepareSlot(index int, pending queuedRequest) error {
	ref := requestAdapter(pending)
	old := s.slots[index]
	if old.adapterRef() == ref {
		s.trimSnapshots(pending, index, 0)
		return nil
	}

	view := s.findAdapter(ref)
	var base adapterModel
	var checkpoint *lora.Checkpoint
	var reserve int64
	if ref != (manifest.AdapterRef{}) && view == nil {
		var ok bool
		base, ok = s.r.Model.(adapterModel)
		if !ok {
			return fmt.Errorf("model does not support MLX LoRA")
		}
		var err error
		checkpoint, err = lora.Inspect(ref, base.AdapterLayout())
		if err != nil {
			return err
		}
		reserve = checkpoint.Bytes
	}

	if old != nil {
		old.cache.close()
		old.scoreCache.close()
		old.releaseAdapter(s.r.checkpoints)
		s.slots[index] = nil
	}
	s.trimSnapshots(pending, index, reserve)
	if checkpoint != nil {
		var err error
		view, err = s.r.loadAdapter(base, ref, checkpoint)
		if err != nil {
			return err
		}
	}
	if view != nil {
		view.slots++
	}
	s.slots[index] = &batchSlot{id: index, adapter: view}
	return nil
}

func (r *Runner) loadAdapter(base adapterModel, ref manifest.AdapterRef, checkpoint *lora.Checkpoint) (*adapterView, error) {
	factors, arrays, err := checkpoint.Load()
	if err != nil {
		return nil, err
	}
	mlx.Eval(arrays...)
	weights := mlx.NewScope()
	weights.Attach(arrays...)
	view := &Runner{
		Model:         base.WithAdapter(factors),
		Sampler:       r.Sampler,
		Tokenizer:     r.Tokenizer,
		grammarEngine: r.grammarEngine,
		contextLength: r.contextLength,
		parallel:      r.parallel,
	}
	return &adapterView{ref: ref, runner: view, weights: weights}, nil
}
