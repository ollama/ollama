package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/molmo3"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// Synthetic weights run the real vision, grounding, decoder and KV paths.
func loadSchedulerMolmoImages(t *mlxtest.T, m *molmo3.Model) {
	t.Helper()
	shapes := map[string][]int{
		"model.transformer.wte.embedding": {8, 8}, "model.transformer.wte.new_embedding": {128, 8},
		"model.transformer.ln_f.weight": {8}, "lm_head.weight": {136, 8},
		"model.transformer.blocks.0.att_proj.weight": {24, 8}, "model.transformer.blocks.0.attn_out.weight": {8, 8},
		"model.transformer.blocks.0.ff_proj.weight": {16, 8}, "model.transformer.blocks.0.ff_out.weight": {8, 8},
		"model.transformer.blocks.0.attn_norm.weight": {8}, "model.transformer.blocks.0.ff_norm.weight": {8},
		"model.transformer.blocks.0.q_norm.weight": {8}, "model.transformer.blocks.0.k_norm.weight": {8},
		"model.vit.patch_embedding.weight": {8, 588}, "model.vit.patch_embedding.bias": {8}, "model.vit.positional_embedding": {729, 8},
		"model.subpatch_pos_embed.proj.weight": {16, 1536}, "model.subpatch_pos_embed.proj.bias": {16},
		"model.connector.positional_embeddings.bias": {9, 16},
		"model.connector.image_projector.w1.weight":  {8, 8}, "model.connector.image_projector.w2.weight": {8, 8}, "model.connector.image_projector.w3.weight": {8, 8},
		"model.x_norm.weight":  {8},
		"model.patch_k.weight": {4, 8}, "model.patch_k.bias": {4}, "model.patch_q.weight": {4, 8}, "model.patch_q.bias": {4},
		"model.subpatch_q.weight": {2, 8}, "model.subpatch_q.bias": {2}, "model.loc_q.weight": {16, 8}, "model.loc_q.bias": {16},
		"model.subpatch_hidden.weight": {4, 16}, "model.subpatch_hidden.bias": {4},
		"model.subpatch_loc_k.w_in1.weight": {16, 4}, "model.subpatch_loc_k.w_in2.weight": {16, 8},
		"model.subpatch_loc_k.w_out.weight": {18, 8}, "model.subpatch_loc_k.w_out.bias": {18},
		"model.build_subpatch_embeddings.weight": {8, 4}, "model.build_subpatch_embeddings.bias": {8},
		"model.build_location_embeddings.weight": {16, 8},
		"model.subpatch_conv.proj.weight":        {4, 16, 1, 1}, "model.subpatch_conv.proj.bias": {4},
		"model.subpatch_conv.conv.weight": {4, 4, 3, 3}, "model.subpatch_conv.conv.bias": {4},
		"model.mask_q.weight": {7, 8}, "model.mask_q.bias": {7},
		"model.mask_affinity.conv.weight": {128, 16, 3, 3}, "model.mask_affinity.conv.bias": {128},
	}
	for _, name := range []string{"wq", "wk", "wv"} {
		shapes["model.connector.image_pooling_2d."+name+".weight"] = []int{8, 16}
		shapes["model.connector.image_pooling_2d."+name+".bias"] = []int{8}
	}
	for i := range 2 {
		prefix := fmt.Sprintf("model.vit.transformer.resblocks.%d.", i)
		for _, name := range []string{"attention.wq", "attention.wk", "attention.wv", "attention.wo", "feed_forward.w1", "feed_forward.w2"} {
			shapes[prefix+name+".weight"] = []int{8, 8}
			shapes[prefix+name+".bias"] = []int{8}
		}
		for _, name := range []string{"attention_norm", "ffn_norm"} {
			shapes[prefix+name+".weight"] = []int{8}
			shapes[prefix+name+".bias"] = []int{8}
		}
	}
	weights := make(map[string]*mlx.Array, len(shapes))
	for name, shape := range shapes {
		n := 1
		for _, d := range shape {
			n *= d
		}
		values := make([]float32, n)
		if strings.HasSuffix(name, "weight") && (strings.Contains(name, "norm") || strings.Contains(name, "ln_f")) {
			for i := range values {
				values[i] = 1
			}
		}
		weights[name] = mlx.FromValues(values, shape...)
	}
	if err := m.LoadWeights(weights); err != nil {
		t.Fatal(err)
	}
	loadSchedulerMolmo(m)
}

func schedulerImageRequest(t *mlxtest.T, m *molmo3.Model, limit, images int) request {
	t.Helper()
	var pngBytes bytes.Buffer
	if err := png.Encode(&pngBytes, image.NewRGBA(image.Rect(0, 0, 16, 16))); err != nil {
		t.Fatal(err)
	}
	segments := []model.Segment{{Tokens: []int32{0}}}
	for range images {
		segments = append(segments, model.Segment{Kind: "image", Data: pngBytes.Bytes()})
	}
	segments = append(segments, model.Segment{Tokens: []int32{1}})
	prepared, err := m.PrepareMedia(segments)
	if err != nil {
		t.Fatal(err)
	}
	items, err := bindItems(prepared, segments)
	if err != nil {
		t.Fatal(err)
	}
	req := documentRequest(t, prepared.Tokens, limit)
	req.MediaItems, req.Layout = items, prepared.Layout
	return req
}

func closeGroundingScheduler(s *batchScheduler) {
	for _, slot := range s.slots {
		if slot == nil {
			continue
		}
		if slot.request != nil && !slot.request.finished {
			s.finish(slot, context.Canceled)
		}
		if slot.cache != nil {
			slot.cache.close()
		}
	}
	s.r.Sampler.Free()
}

func TestMolmoGroundedFreshPrefill(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		ordinary := schedulerImageRequest(t, m, 1, 1)
		ordinary.JSONDocument = false
		mlx.Scoped(func() { s.admitGeneration(ordinary, 0) })
		for range 8 {
			mlx.Scoped(func() { s.step() })
		}
		if s.slots[0].request != nil {
			t.Fatal("ordinary warmup did not finish")
		}
		document := schedulerImageRequest(t, m, 2, 1)
		mlx.Scoped(func() { s.admitGeneration(document, 0) })
		owned := s.slots[0].request
		if owned == nil {
			t.Fatal("document request was rejected")
		}
		if len(owned.session.remaining) != len(document.Tokens) {
			t.Fatalf("grounded request reused %d prompt tokens", len(document.Tokens)-len(owned.session.remaining))
		}
	})
}

func TestMolmoGroundedDraftMaintenance(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		draftCaches, _ := newMTPTestCaches(1)
		draft := &fakeKVDraft{draftCaches: draftCaches}
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		r.cache = newPrefixCache(m.NewCaches())
		r.spec = newSpeculation(r, pipelineSlot, draft, r.cache.caches, draftCaches)
		defer r.cache.close()
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 2, 2)
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		owner := s.slots[0].request
		if owner == nil {
			t.Fatal("document request was rejected")
		}
		for range 10 {
			mlx.Scoped(func() { s.step() })
		}
		var final CompletionResponse
		for len(req.Responses) > 0 {
			res := <-req.Responses
			if res.Error != nil {
				t.Fatal(res.Error)
			}
			if res.Done {
				final = res
			}
		}
		if !final.Done || owner.spec.enabled || owner.spec.stats.drafted != 0 {
			t.Fatalf("document drafted or failed: final=%+v spec=%+v", final, owner.spec)
		}
		for i, kv := range s.slots[0].cache.caches {
			if got, want := kv.Offset(), len(req.Tokens)-1; got != want {
				t.Fatalf("cache %d offset %d, want prompt lookahead boundary %d", i, got, want)
			}
		}
		if len(draft.extends) == 0 {
			t.Fatal("parked draft cache was not maintained")
		}
	})
}

func TestMolmoGroundedCancellationIsolation(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192), parallel: 2}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer closeGroundingScheduler(s)
		a, b := schedulerImageRequest(t, m, 5, 1), schedulerImageRequest(t, m, 2, 1)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		a.Ctx = ctx
		b.Tokens[len(b.Tokens)-1] = 3
		mlx.Scoped(func() { s.admitGeneration(a, 0); s.admitGeneration(b, 1) })
		first, second := s.slots[0].request, s.slots[1].request
		ga, gb := first.grounding, second.grounding
		if ga == gb {
			t.Fatal("requests share a grounding owner")
		}
		mlx.Scoped(func() { s.step() })
		if len(a.Responses) != 0 {
			t.Fatal("provisional document content escaped")
		}
		cancel()
		for range 10 {
			mlx.Scoped(func() { s.step() })
		}
		if _, ok := <-a.Responses; ok {
			t.Fatal("canceled request emitted a response")
		}
		if !first.finished || first.grounding != nil {
			t.Fatal("canceled request retained state")
		}
		if _, err := ga.Document(nil, false); err == nil {
			t.Fatal("canceled grounding remains usable")
		}
		var content strings.Builder
		var final CompletionResponse
		for len(b.Responses) > 0 {
			res := <-b.Responses
			if res.Error != nil {
				t.Fatal(res.Error)
			}
			content.WriteString(res.Content)
			if res.Done {
				final = res
			}
		}
		var document struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal([]byte(content.String()), &document); err != nil {
			t.Fatal(err)
		}
		if document.Text != "45" || !final.Done {
			t.Fatalf("peer was changed by cancellation: %q %+v", content.String(), final)
		}
		if _, err := gb.Document(nil, false); err == nil {
			t.Fatal("completed peer retained grounding")
		}
	})
}

func TestMolmoGroundedPrefillErrorAccounting(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 2, 1)
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		owner := s.slots[0].request
		g, p := owner.grounding, owner.prefill
		closed, err := m.NewGrounding(req.Tokens, nil)
		if err != nil {
			t.Fatal(err)
		}
		closed.Close()
		// Inject a concrete closed capture target; encoding and Forward still run.
		p.grounding = closed
		mlx.Scoped(func() { s.step() })
		if p.position != len(req.Tokens)-1 || p.processed != p.position {
			t.Fatalf("forwarded prefill lost its position: %d/%d", p.position, p.processed)
		}
		if !owner.finished || owner.grounding != nil || len(owner.responses) != 1 || owner.responses[0].Error == nil || owner.responses[0].Done {
			t.Fatalf("capture error produced success or retained state: %+v", owner.responses)
		}
		if _, err := g.Document(nil, false); err == nil {
			t.Fatal("capture error leaked request owner")
		}
	})
}

func TestMolmoGroundedResolverErrorAccounting(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 4, 1)
		mlx.Scoped(func() { s.admitGeneration(req, 0); s.step() })
		owner := s.slots[0].request
		g := owner.grounding
		d := owner.decoder.(*groundingDecoder)
		position := d.position
		// Force a real model validation error after Forward, not a fake decoder.
		d.scope.Discard(d.pending.Arrays()...)
		d.pending = sample.Result{Token: mlx.FromValues([]int32{m.Config.PointSubpatchID}, 1)}
		d.scope.Attach(d.pending.Arrays()...)
		mlx.Scoped(func() { s.step() })
		if d.position != position+1 {
			t.Fatalf("resolver error lost forwarded position: %d, want %d", d.position, position+1)
		}
		if got := fmt.Sprint(owner.session.outputs); got != "[2 131]" {
			t.Fatalf("resolver error output accounting %s", got)
		}
		if !owner.finished || len(owner.responses) != 1 || owner.responses[0].Error == nil || owner.responses[0].Done {
			t.Fatalf("resolver error responses = %+v", owner.responses)
		}
		if _, err := g.Document(nil, false); err == nil {
			t.Fatal("resolver error leaked grounding")
		}
		if results, _, _ := d.drain(); len(results) != 0 {
			t.Fatal("failed pending token drained twice")
		}
	})
}

func TestMolmoGroundedDrainDoesNotResolve(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 4, 1)
		mlx.Scoped(func() { s.admitGeneration(req, 0); s.step() })
		owner := s.slots[0].request
		d := owner.decoder.(*groundingDecoder)
		position := d.position
		d.scope.Discard(d.pending.Arrays()...)
		d.pending = sample.Result{Token: mlx.FromValues([]int32{m.Config.PointSubpatchID}, 1)}
		d.scope.Attach(d.pending.Arrays()...)
		mlx.Scoped(func() { s.finish(s.slots[0], nil) })
		if d.position != position || owner.output.generated != 1 {
			t.Fatal("drain forwarded or counted the overshoot")
		}
		if len(owner.responses) != 1 || !owner.responses[0].Done || owner.responses[0].Error != nil {
			t.Fatalf("drain resolved orphan subpatch: %+v", owner.responses)
		}
		var doc struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal([]byte(owner.responses[0].Content), &doc); err != nil || doc.Text != "2" {
			t.Fatalf("overshoot entered document: %+v, %v", doc, err)
		}
		if got := fmt.Sprint(owner.session.outputs); got != "[2 131]" {
			t.Fatalf("drained outputs = %s", got)
		}
		if results, _, _ := d.drain(); len(results) != 0 {
			t.Fatal("pending token drained twice")
		}
	})
}

func TestMolmoGroundedSeedErrorIsNotOutput(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 4, 1)
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		owner := s.slots[0].request
		if owner == nil {
			t.Fatal("document request was rejected")
		}
		// Inject a malformed seed after admission's prompt validation.
		req.Tokens[len(req.Tokens)-1] = m.Config.PointSubpatchID
		mlx.Scoped(func() { s.step() })
		d := owner.decoder.(*groundingDecoder)
		if d.position != len(req.Tokens) || len(owner.session.outputs) != 0 || owner.output.generated != 0 {
			t.Fatalf("seed entered generated accounting: position=%d outputs=%v generated=%d", d.position, owner.session.outputs, owner.output.generated)
		}
		if !owner.finished || len(owner.responses) != 1 || owner.responses[0].Error == nil || owner.responses[0].Done {
			t.Fatalf("seed failure returned success: %+v", owner.responses)
		}
	})
}

func TestMolmoGroundedChunkedPrefill(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		var data bytes.Buffer
		if err := png.Encode(&data, image.NewRGBA(image.Rect(0, 0, 16, 16))); err != nil {
			t.Fatal(err)
		}
		segments := []model.Segment{{Tokens: []int32{0}}, {Kind: "image", Data: data.Bytes()}, {Tokens: make([]int32, prefillChunkSize()+1)}, {Kind: "image", Data: data.Bytes()}, {Tokens: []int32{1}}}
		prepared, err := m.PrepareMedia(segments)
		if err != nil {
			t.Fatal(err)
		}
		items, err := bindItems(prepared, segments)
		if err != nil {
			t.Fatal(err)
		}
		req := documentRequest(t, prepared.Tokens, 2)
		req.MediaItems, req.Layout = items, prepared.Layout
		mlx.Scoped(func() { s.admitGeneration(req, 0) })
		owner := s.slots[0].request
		mlx.Scoped(func() { s.step() })
		if owner.prefill == nil || owner.prefill.processed == 0 {
			t.Fatal("fixture did not cross multiple prefill chunks")
		}
		for range 12 {
			mlx.Scoped(func() { s.step() })
		}
		var final CompletionResponse
		for len(req.Responses) > 0 {
			res := <-req.Responses
			if res.Error != nil {
				t.Fatal(res.Error)
			}
			if res.Done {
				final = res
			}
		}
		if !final.Done || final.EvalCount != 2 || owner.grounding != nil {
			t.Fatalf("chunked document did not finish: %+v", final)
		}
		for _, item := range items {
			if item.item.MediaData != nil {
				t.Fatal("prefilled pixels retained")
			}
		}
	})
}

func TestMolmoGroundedFinishHonorsCancellation(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192)}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 1)}
		defer closeGroundingScheduler(s)
		req := schedulerImageRequest(t, m, 4, 1)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		req.Ctx = ctx
		mlx.Scoped(func() { s.admitGeneration(req, 0); s.step() })
		owner := s.slots[0].request
		cancel()
		// A cancellation can arrive after the scheduler's initial context check.
		mlx.Scoped(func() { s.finish(s.slots[0], nil) })
		if len(owner.responses) != 1 || owner.responses[0].Error == nil || owner.responses[0].Done || owner.responses[0].Content != "" {
			t.Fatalf("canceled finish serialized success: %+v", owner.responses)
		}
		if owner.grounding != nil {
			t.Fatal("canceled finish retained grounding")
		}
	})
}

func TestMolmoGroundedMixedLifecycle(t *testing.T) {
	m := schedulerMolmo(t, true)
	mlxtest.Run(t, func(t *mlxtest.T) {
		loadSchedulerMolmoImages(t, m)
		r := &Runner{Model: m, Tokenizer: m.Tokenizer(), Sampler: sample.New(8192), parallel: 2}
		s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
		defer closeGroundingScheduler(s)
		document := schedulerImageRequest(t, m, 2, 2)
		ordinary := documentRequest(t, []int32{3}, 2)
		ordinary.JSONDocument = false
		mlx.Scoped(func() { s.admitGeneration(document, 0); s.admitGeneration(ordinary, 1) })
		owner := s.slots[0].request
		if owner == nil {
			t.Fatal("document request was rejected")
		}
		grounding := owner.grounding
		mlx.Scoped(func() { s.step() })
		if _, ok := owner.decoder.(*groundingDecoder); !ok {
			t.Fatalf("image document decoder = %T, want grounding decoder", owner.decoder)
		}
		for range 10 {
			mlx.Scoped(func() { s.step() })
		}
		var content strings.Builder
		var final CompletionResponse
		for len(document.Responses) > 0 {
			res := <-document.Responses
			if res.Error != nil {
				t.Fatal(res.Error)
			}
			content.WriteString(res.Content)
			if res.Done {
				final = res
			}
		}
		var decoded struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal([]byte(content.String()), &decoded); err != nil {
			t.Fatal(err)
		}
		if decoded.Text != "23" || !final.Done || final.EvalCount != 2 {
			t.Fatalf("document = %q, final = %+v", content.String(), final)
		}
		text, ordinaryFinal := collectResponses(ordinary.Responses)
		if text != "45" || !ordinaryFinal.Done {
			t.Fatalf("ordinary peer stalled or changed: %q %+v", text, ordinaryFinal)
		}
		if _, err := grounding.Document(nil, false); err == nil {
			t.Fatal("finished grounding owner remains open")
		}
		if offset := s.slots[0].cache.minCacheOffset(); offset > len(document.Tokens) {
			t.Fatalf("published generated grounding KV through offset %d beyond prompt %d", offset, len(document.Tokens))
		}
		if _, matched := findBestMatch(s.slots[0].cache.root, owner.session.storedKeys()); matched > len(document.Tokens) {
			t.Fatalf("generated grounding prefix became reusable through %d tokens", matched)
		}
		if got := fmt.Sprint(owner.session.outputs); got != "[2 3 4]" {
			t.Fatalf("output accounting = %s", got)
		}
	})
}
