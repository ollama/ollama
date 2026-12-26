package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

func testRunnerCheckpoints(m *manifest.Manifest, dir string) *runnerCheckpoints {
	return &runnerCheckpoints{manifest: m, dir: dir, ready: make(chan struct{}, 1), stores: make(map[string]*checkpointCache), idleAge: time.Hour, diskTTL: checkpointDiskTTL}
}

func TestCheckpointSourceMetadataFailureStillSaves(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	ctx := t.Context()
	root := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			s := c.beginScore([]int32{1, 2, 3}, nil)
			checkpointTestFeed(c.caches, s.remaining)
			s.close()
			p := testRunnerCheckpoints(cacheManifest, root)
			defer p.close()
			source, err := cacheModelSource(cacheManifest)
			if err != nil {
				t.Fatal(err)
			}
			runtimeID, modelID, err := cacheIdentity(cacheManifest, c, p.layout, source)
			if err != nil {
				t.Fatal(err)
			}
			// A directory makes source publication fail even when tests run
			// as a user who can bypass ordinary file permission restrictions.
			dir := filepath.Join(p.dir, runtimeID+"-"+modelID)
			if err := os.MkdirAll(filepath.Join(dir, ".model"), 0o700); err != nil {
				t.Fatal(err)
			}
			d := p.open(c)
			if d == nil {
				t.Fatal("source metadata failure disabled disk persistence")
			}
			if removedCacheModel(ctx, dir) {
				t.Fatal("unavailable source metadata authorized model-removal cleanup")
			}
			node := c.activePath[len(c.activePath)-1]
			p.completed(s)
			r := &Runner{checkpoints: p}
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			if len(d.saved) != 1 || !d.saved[0].record.matchesNode(node) {
				t.Fatal("checkpoint was not saved after source metadata failure")
			}
			if _, err := os.Stat(d.saved[0].file.Path()); err != nil {
				t.Fatal(err)
			}
		})
	})
}

func TestCheckpointWakeDeadlines(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, name := range []string{"coalesce", "failed", "idle", "warm", "writing", "immediate"} {
		t.Run(name, func(t *testing.T) {
			p := testRunnerCheckpoints(cacheManifest, t.TempDir())
			c := newPrefixCache(nil)
			c.ensureRoot()
			tip := c.root.appendChild([]trieKey{1}, 1)
			due := time.Now().Add(10 * time.Millisecond)
			q := &pendingCheckpoint{cache: c, tip: tip, store: &checkpointCache{}, nodes: []*trieNode{tip}, writeAfter: due}
			p.pending = append(p.pending, q)
			switch name {
			case "failed":
				q.err = errors.New("disk full")
			case "idle":
				q.nodes = nil
				q.saved = filepath.Join(t.TempDir(), "saved.kv")
				if err := os.WriteFile(q.saved, nil, 0o600); err != nil {
					t.Fatal(err)
				}
				q.used = due.Add(-p.idleAge)
			case "warm":
				q.nodes = nil
				p.idleAge = -1
			case "writing":
				q.store.job = &checkpointWrite{}
			case "immediate":
				q.writeAfter = time.Time{}
				due = time.Time{}
			}
			timer := p.timer()
			if name == "warm" || name == "writing" || name == "failed" {
				if timer != nil {
					t.Fatal("policy or I/O completion should wait without polling")
				}
				return
			}
			select {
			case at := <-timer:
				if at.Before(due) {
					t.Fatal("timer fired before the policy deadline")
				}
			case <-time.After(5 * time.Second):
				t.Fatal("policy deadline did not wake the scheduler")
			}
		})
	}
}

func TestCheckpointCompletionBeforeWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := &checkpointCache{job: &checkpointWrite{}, ready: make(chan struct{}, 1)}
		d.io(func() checkpointIOResult { return checkpointIOResult{} })
		// Let the operation finish before registering interest in its notification.
		synctest.Wait()
		select {
		case result := <-d.job.done:
			if result.err != nil {
				t.Fatal(result.err)
			}
		default:
			t.Fatal("I/O result was not delivered")
		}
		select {
		case <-d.ready:
		default:
			t.Fatal("completion notification was lost before the waiter arrived")
		}
	})
}

func TestCheckpointIdleSchedulerWrites(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	worker := mlxtest.Worker(t)
	root := t.TempDir()
	r := &Runner{Model: &cachedRowTestModel{}, parallel: 1, Requests: make(chan queuedRequest), mlxThread: worker, checkpoints: testRunnerCheckpoints(cacheManifest, root)}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- (&batchScheduler{r: r}).run(ctx, ctx.Done()) }()
	defer func() {
		cancel()
		<-done
		if err := worker.Do(context.Background(), func() error { r.checkpoints.close(); return nil }); err != nil {
			t.Fatal(err)
		}
	}()
	input := &model.PreparedRequest{Tokens: []int32{1, 2, 3}}
	req := &evaluationRequest{ctx: ctx, done: make(chan error), open: func(slot *batchSlot, peers []*prefixCache) (*evaluationState, error) {
		return r.openEvaluation(slot, input, nil, func(h *mlx.Array) error { mlx.Eval(h); return nil }), nil
	}}
	r.Requests <- req
	// The checkpoint notification precedes the unbuffered completion handoff.
	// Hold that handoff while shortening the deadline so the scheduler cannot
	// read its timer concurrently. The normal idle loop must do the saving.
	select {
	case <-r.checkpoints.ready:
		for _, q := range r.checkpoints.pending {
			q.writeAfter = time.Now().Add(10 * time.Millisecond)
		}
	case <-time.After(5 * time.Second):
		t.Error("completed request did not queue a checkpoint")
	}
	if err := <-req.done; err != nil {
		t.Fatal(err)
	}
	// Observe only filesystem publication. There is no next request, shutdown,
	// or flush call to make the writer progress.
	deadline := time.After(5 * time.Second)
	tick := time.NewTicker(10 * time.Millisecond)
	defer tick.Stop()
	for {
		files, err := filepath.Glob(filepath.Join(root, "*", "*.kv"))
		if err != nil {
			t.Fatal(err)
		}
		if len(files) > 0 {
			return
		}
		select {
		case <-deadline:
			t.Fatal("idle scheduler did not publish the completed request")
		case <-tick.C:
		}
	}
}

func TestCheckpointAbortDrainsIO(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, phase := range []string{"open", "write", "publish"} {
		t.Run(phase, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					p := testRunnerCheckpoints(cacheManifest, root)
					defer p.close()
					d := p.open(c)
					if err := d.start(c, c.activePath[len(c.activePath)-1], nil); err != nil {
						t.Fatal(err)
					}
					for {
						select {
						case <-d.ready:
						case <-ctx.Done():
							t.Fatal(ctx.Err())
						}
						// The file operation has finished, but its result still belongs
						// to the completion channel when abort takes ownership of it.
						j := d.job
						if phase == "open" || phase == "write" && j.writer != nil || phase == "publish" && j.layer == len(j.counts) {
							break
						}
						if _, err := d.step(); err != nil {
							t.Fatal(err)
						}
					}
					d.abort()
					if d.job != nil || c.minCacheOffset() != 3 {
						t.Fatal("abort left a job or changed the live cache")
					}
					entries, err := os.ReadDir(d.store.dir)
					if err != nil {
						t.Fatal(err)
					}
					var files int
					for _, entry := range entries {
						if entry.Name() == ".active" || entry.Name() == ".model" {
							continue
						}
						if phase != "publish" || filepath.Ext(entry.Name()) != ".kv" {
							t.Fatalf("abort left %q", entry.Name())
						}
						file, _, err := mlx.OpenTensorFile(filepath.Join(d.store.dir, entry.Name()))
						if err != nil {
							t.Fatal(err)
						}
						file.Close()
						files++
					}
					if phase == "publish" && files != 1 {
						t.Fatalf("lost completed publication: files=%d", files)
					}
				})
			})
		})
	}
}

func TestCheckpointFlushSkipsCompactedNodes(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	root := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			session := c.beginScore([]int32{1, 2, 3}, nil)
			checkpointTestFeed(c.caches, session.remaining)
			session.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			r.checkpoints.completed(session)
			q := r.checkpoints.current(c)
			q.nodes = append([]*trieNode{{}, {}, {}}, q.nodes...)
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			if len(q.store.saved) != 1 || !q.canRelease() {
				t.Fatal("stale prompt nodes stranded the final reply write")
			}
		})
	})
}

func TestCheckpointFlushDuringCompaction(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, target := range []string{"prompt", "reply", "published-prompt"} {
		t.Run(target, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			root := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3, 4, 5, 6, 7}, nil)
					s.schedulePrefillSnapshots([]int{4})
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					r.checkpoints.completed(s)
					<-r.checkpoints.ready
					q := r.checkpoints.current(c)
					node := c.activePath[1]
					if target == "reply" {
						node = c.activePath[2]
					}
					if err := q.store.start(c, node, nil); err != nil {
						t.Fatal(err)
					}
					q.store.job.pending = q
					q.nodes = nil
					// Consume completed I/O on the MLX thread. Stop either after
					// staging starts or just before accepting the published file.
					for {
						select {
						case <-q.store.ready:
						case <-ctx.Done():
							t.Fatal(ctx.Err())
						}
						job := q.store.job
						if err := job.completeIO(<-job.done); err != nil {
							t.Fatal(err)
						}
						if target == "published-prompt" && job.metadata > 0 {
							break
						}
						if _, err := q.store.step(); err != nil {
							t.Fatal(err)
						}
						if target != "published-prompt" {
							break
						}
					}
					// Eviction merges the prompt and reply in place, without
					// beginning another request or changing the cache epoch.
					c.evictNode(c.activePath[1])
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
					if !q.canRelease() {
						t.Fatal("compaction stranded the completed reply")
					}
					for _, saved := range q.store.saved {
						if saved.file.Path() == q.saved && len(saved.record.Keys) != 7 {
							t.Fatalf("marked %d-token prompt as a durable copy of the 7-token reply", len(saved.record.Keys))
						}
					}
				})
			})
		})
	}
}

func TestCheckpointSchedulerShutdown(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	worker := mlxtest.Worker(t)
	root := t.TempDir()
	r := &Runner{Model: &cachedRowTestModel{}, parallel: 1, Requests: make(chan queuedRequest), mlxThread: worker, checkpoints: testRunnerCheckpoints(cacheManifest, root)}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- (&batchScheduler{r: r}).run(ctx, ctx.Done()) }()
	input := &model.PreparedRequest{Tokens: []int32{1, 2, 3, 4, 5}}
	req := &evaluationRequest{ctx: ctx, done: make(chan error, 1), open: func(slot *batchSlot, peers []*prefixCache) (*evaluationState, error) {
		return r.openEvaluation(slot, input, nil, func(h *mlx.Array) error { mlx.Eval(h); return nil }), nil
	}}
	select {
	case r.Requests <- req:
	case <-time.After(10 * time.Second):
		t.Fatal("scheduler did not accept input")
	}
	select {
	case err := <-req.done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("evaluation did not finish")
	}
	// No explicit flush: normal cancellation must finish the queued save
	// before releasing the completed slot's cache.
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("scheduler shutdown: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("scheduler did not shut down")
	}
	if err := worker.Do(context.Background(), func() error {
		r.checkpoints.close()
		r.checkpoints = testRunnerCheckpoints(cacheManifest, root)
		defer r.checkpoints.close()
		c := newPrefixCache(append(r.Model.NewCaches(), cache.NewHiddenCache()))
		defer c.close()
		d := r.checkpoints.open(c)
		if d == nil || len(d.saved) != 1 {
			return fmt.Errorf("shutdown discarded the completed checkpoint")
		}
		restore := d.restore(c, input.Tokens, nil, len(input.Tokens), 0)
		if restore == nil {
			return fmt.Errorf("shutdown checkpoint cannot be restored")
		}
		defer restore.close(false)
		for {
			finished, err := restore.step(context.Background())
			if err != nil {
				return err
			}
			if finished {
				break
			}
		}
		if err := restore.commit(); err != nil {
			return err
		}
		if c.minCacheOffset() != len(input.Tokens) {
			return fmt.Errorf("shutdown saved incomplete state")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestCheckpointGenerationSchedulerRestart(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	stepOneLayer(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	root := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			var baseline string
			for round := range 2 {
				tok := newTestTokenizer(t, []int32{7})
				m := &schedulingModel{fakeMTPModel: fakeMTPModel{tok: tok}}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sample.New(4096), parallel: 2, checkpoints: testRunnerCheckpoints(cacheManifest, root)}
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
				req := request{Ctx: context.Background(), Tokens: slices.Repeat([]int32{2}, 12), Responses: make(chan CompletionResponse, 32), CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 3}}, SamplerOpts: sample.Options{Temperature: 0}}
				mlx.Scoped(func() { s.admit(req) })
				if round == 1 && s.slots[0].request.restore == nil {
					t.Fatal("restarted generation did not schedule a disk restore")
				}
				for i := 0; i < 100 && s.slots[0].busy(); i++ {
					mlx.Scoped(func() { s.step() })
				}
				if s.slots[0].busy() {
					t.Fatal("generation stalled")
				}
				var text string
				var final CompletionResponse
				for response := range req.Responses {
					if response.Error != nil {
						t.Fatal(response.Error)
					}
					text += response.Content
					if response.Done {
						final = response
					}
				}
				if !final.Done || final.EvalCount != 3 || final.PromptEvalCachedCount == nil {
					t.Fatalf("incomplete generation: %+v", final)
				}
				if round == 0 {
					baseline = text
				} else if text != baseline || *final.PromptEvalCachedCount != 8 {
					t.Fatalf("restart changed output or reuse: %q vs %q, cached=%d", text, baseline, *final.PromptEvalCachedCount)
				}
				if err := r.flushCheckpoints(ctx); err != nil {
					t.Fatal(err)
				}
				files := 0
				for _, d := range r.checkpoints.stores {
					files += len(d.saved)
				}
				if files != 2 {
					t.Fatalf("repeat rewrote durable prompt/reply state: %d files", files)
				}
				if round == 1 {
					// Interrupt after one layer is restored, before a forward pass.
					// The surviving checkpoint must still work for another request.
					s.slots[0].cache.close()
					requestCtx, cancel := context.WithCancel(context.Background())
					canceled := req
					canceled.Ctx = requestCtx
					canceled.Responses = make(chan CompletionResponse, 32)
					mlx.Scoped(func() { s.admit(canceled); s.step() })
					if s.slots[0].request.restore == nil || s.slots[0].cache.minCacheOffset() == 0 {
						t.Fatal("cancellation fixture did not reach a partial restore")
					}
					cancel()
					mlx.Scoped(func() { s.step() })
					for response := range canceled.Responses {
						t.Fatalf("canceled restore emitted a response: %+v", response)
					}
					if s.slots[0].cache.minCacheOffset() != 0 {
						t.Fatal("canceled request retained partial state")
					}
					retry := req
					retry.Responses = make(chan CompletionResponse, 32)
					mlx.Scoped(func() { s.admit(retry) })
					if s.slots[0].request.restore == nil {
						t.Fatal("cancellation discarded a valid checkpoint")
					}
					for i := 0; i < 100 && s.slots[0].busy(); i++ {
						mlx.Scoped(func() { s.step() })
					}
					if s.slots[0].busy() {
						t.Fatal("retry stalled after cancellation")
					}
					var text string
					for response := range retry.Responses {
						if response.Error != nil {
							t.Fatal(response.Error)
						}
						text += response.Content
					}
					if text != baseline {
						t.Fatalf("retry after cancellation: %q vs %q", text, baseline)
					}
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
				}
				r.checkpoints.idleAge = 0
				mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
				if s.slots[0].cache.minCacheOffset() != 0 || s.slots[0].cache.root != nil {
					t.Fatal("persisted idle cache was not released")
				}
				r.checkpoints.close()
				s.slots[0].cache.close()
				r.Sampler.Free()
			}
		})
	})
}

func TestCheckpointReadoutSchedulerRestart(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	root := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			var baseline []float32
			for round := range 2 {
				m := &cachedRowTestModel{}
				r := &Runner{Model: m, parallel: 2, checkpoints: testRunnerCheckpoints(cacheManifest, root)}
				s := &batchScheduler{r: r, slots: make([]*batchSlot, 2)}
				input := &model.PreparedRequest{Tokens: []int32{1, 2, 3, 4, 5}}
				var state *evaluationState
				var got []float32
				req := &evaluationRequest{ctx: context.Background(), done: make(chan error, 1), open: func(slot *batchSlot, peers []*prefixCache) (*evaluationState, error) {
					state = r.openEvaluation(slot, input, nil, func(h *mlx.Array) error { got = h.Floats(); return nil })
					return state, nil
				}}
				mlx.Scoped(func() { s.admit(req) })
				if round == 1 && state.restore == nil {
					t.Fatal("restarted readout did not schedule a disk restore")
				}
				for i := 0; i < 100 && s.slots[0].busy(); i++ {
					mlx.Scoped(func() { s.step() })
				}
				if s.slots[0].busy() {
					t.Fatal("readout stalled")
				}
				if err := <-req.done; err != nil {
					t.Fatal(err)
				}
				if round == 0 {
					baseline = got
				} else if !slices.Equal(got, baseline) || state.cached != len(input.Tokens) || len(m.shapes) != 0 {
					t.Fatalf("restart changed readout or recomputed it: %v vs %v, cached=%d, shapes=%v", got, baseline, state.cached, m.shapes)
				}
				if err := r.flushCheckpoints(ctx); err != nil {
					t.Fatal(err)
				}
				r.checkpoints.close()
				s.slots[0].scoreCache.close()
			}
		})
	})
}

func TestCheckpointFlushCancellation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			s := c.beginScore([]int32{1, 2, 3}, nil)
			checkpointTestFeed(c.caches, s.remaining)
			s.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			r.checkpoints.completed(s)
			canceled, stop := context.WithCancel(ctx)
			stop()
			if err := r.flushCheckpoints(canceled); !errors.Is(err, context.Canceled) {
				t.Fatalf("canceled flush returned %v", err)
			}
			d := r.checkpoints.open(c)
			guard, err := d.store.lock(ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer guard.Close()
			mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
			blocked, stop := context.WithTimeout(ctx, 50*time.Millisecond)
			defer stop()
			if err := r.flushCheckpoints(blocked); !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("flush waiting for a peer's allocation lock returned %v", err)
			}
			if d.job == nil || c.minCacheOffset() != 3 {
				t.Fatal("flush timeout lost the pending write or live state")
			}
			guard.Close()
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			if len(d.saved) != 1 || c.minCacheOffset() != 3 {
				t.Fatalf("flush lost state: saved=%d, live=%d", len(d.saved), c.minCacheOffset())
			}
		})
	})
}

func TestCheckpointFlushDiskLimit(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, phase := range []string{"admission", "write"} {
		t.Run(phase, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					r.checkpoints.completed(s)
					d := r.checkpoints.open(c)
					reserve := d.store.reserve
					if phase == "admission" {
						d.store.limit = 1
					} else {
						// The file worker fails its free-space reservation after start.
						d.store.reserve = math.MaxInt64
					}
					if err := r.flushCheckpoints(ctx); err == nil {
						t.Fatal("flush reported success without room for a checkpoint")
					}
					if len(d.saved) != 0 || d.job != nil || c.minCacheOffset() != 3 {
						t.Fatalf("failed flush changed live cache or left a writer: saved=%d, live=%d, writer=%v", len(d.saved), c.minCacheOffset(), d.job != nil)
					}
					if q := r.checkpoints.current(c); q == nil || q.err == nil {
						t.Fatal("failed save was not stopped")
					}
					if r.checkpoints.timer() != nil {
						t.Fatal("failed save scheduled another attempt without new work")
					}
					// Freeing space does not itself reschedule the old save. A new
					// completed request supplies fresh state and allows another attempt.
					d.store.limit = 1 << 30
					d.store.reserve = reserve
					mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
					if d.job != nil || len(d.saved) != 0 {
						t.Fatal("maintenance retried a failed save")
					}
					s = c.beginScore([]int32{1, 2, 3, 4}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r.checkpoints.completed(s)
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
					if len(d.saved) == 0 || !r.checkpoints.current(c).canRelease() {
						t.Fatal("new completion did not recover after disk space became available")
					}
				})
			})
		})
	}
}

func TestCheckpointFlushContinuesAfterFailure(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, phase := range []string{"admission", "write"} {
		t.Run(phase, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					var saves []*pendingCheckpoint
					for _, layers := range [][]cache.Cache{{cache.NewKVCache()}, checkpointTestCaches()} {
						c := newPrefixCache(layers)
						defer c.close()
						s := c.beginScore([]int32{1, 2, 3}, nil)
						checkpointTestFeed(c.caches, s.remaining)
						s.close()
						r.checkpoints.completed(s)
						saves = append(saves, r.checkpoints.current(c))
					}
					failed, healthy := saves[0], saves[1]
					if phase == "admission" {
						failed.store.store.limit = 1
					} else {
						failed.store.store.reserve = math.MaxInt64
					}
					err := r.flushCheckpoints(ctx)
					if failed.err == nil || !errors.Is(err, failed.err) {
						t.Fatalf("flush error = %v, failed save = %v", err, failed.err)
					}
					if !healthy.canRelease() || len(healthy.store.saved) != 1 {
						t.Fatalf("independent save was abandoned: saved=%d, error=%v", len(healthy.store.saved), healthy.err)
					}
					for _, q := range saves {
						if q.store.job != nil || q.cache.minCacheOffset() != 3 {
							t.Fatal("flush left an active writer or changed resident state")
						}
					}
				})
			})
		})
	}
}

func TestCheckpointReleaseKeepsUnsavedBranch(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			for i, tokens := range [][]int32{{1, 2, 3}, {1, 20, 30}} {
				s := c.beginScore(tokens, nil)
				checkpointTestFeed(c.caches, s.remaining)
				s.close()
				r.checkpoints.completed(s)
				d := r.checkpoints.open(c)
				if i == 0 {
					d.store.limit = 1
					if err := r.flushCheckpoints(ctx); err == nil {
						t.Fatal("expected first conversation's save to fail")
					}
					d.store.limit = 1 << 30
				} else if err := r.flushCheckpoints(ctx); err != nil {
					t.Fatal(err)
				}
			}
			if !r.checkpoints.current(c).canRelease() {
				t.Fatal("latest conversation must be saved")
			}
			r.checkpoints.idleAge = 0
			if release := r.checkpoints.maintain([]*prefixCache{c}); len(release) != 0 {
				t.Fatalf("idle release would discard an unsaved conversation: %v", release)
			}
			if victims := r.checkpoints.savedVictims([]*prefixCache{c}, []*prefixCache{c}, nil); len(victims) != 0 {
				t.Fatalf("saved-state reclamation would discard an unsaved conversation: %v", victims)
			}
			s := c.beginScore([]int32{1, 2, 3}, nil)
			if len(s.remaining) != 0 {
				t.Fatalf("old conversation lost resident reuse: %v", s.remaining)
			}
			s.close()
		})
	})
}

func TestCheckpointReleaseSavedBranches(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, state := range []string{"saved", "removed", "different_prefix", "prefix_only", "longer_only"} {
		t.Run(state, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					conversations := [][]int32{{1, 2, 3}, {1, 20, 30}}
					var history *savedCheckpoint
					for i, tokens := range conversations {
						s := c.beginScore(tokens, nil)
						checkpointTestFeed(c.caches, s.remaining)
						s.close()
						r.checkpoints.completed(s)
						if err := r.flushCheckpoints(ctx); err != nil {
							t.Fatal(err)
						}
						if i == 0 {
							history = r.checkpoints.open(c).saved[0]
						}
					}
					if len(r.checkpoints.pending) != 1 || !r.checkpoints.current(c).canRelease() {
						t.Fatal("expected only the latest saved request to remain pending")
					}
					switch state {
					case "removed":
						if err := os.Remove(history.file.Path()); err != nil {
							t.Fatal(err)
						}
					case "different_prefix":
						history.record.Keys = []trieKey{9, 2, 3}
					case "prefix_only":
						history.record.Keys = []trieKey{1, 2}
					case "longer_only":
						history.record.Keys = []trieKey{1, 2, 3, 4}
					}
					want := []int(nil)
					if state == "saved" {
						want = []int{0}
					}
					slots := []*prefixCache{c}
					if victims := r.checkpoints.savedVictims(slots, slots, nil); !slices.Equal(victims, want) {
						t.Fatalf("saved victims = %v, want %v", victims, want)
					}
					r.checkpoints.idleAge = 0
					if len(want) > 0 && r.checkpoints.timer() == nil {
						t.Fatal("saved branches did not schedule idle release")
					}
					release := r.checkpoints.maintain(slots)
					if !slices.Equal(release, want) {
						t.Fatalf("idle release = %v, want %v", release, want)
					}
					if len(release) == 0 {
						return
					}
					d := r.checkpoints.open(c)
					r.checkpoints.release(slots, release)
					if c.root != nil || c.minCacheOffset() != 0 {
						t.Fatal("release retained resident history")
					}
					for _, tokens := range conversations {
						restore := d.restore(c, tokens, nil, len(tokens), 0)
						if restore == nil {
							t.Fatalf("released conversation %v has no disk restore point", tokens)
						}
						if _, err := restore.stepAll(ctx); err != nil {
							t.Fatal(err)
						}
						if err := restore.commit(); err != nil {
							t.Fatal(err)
						}
						s := c.beginScore(tokens, nil)
						if len(s.remaining) != 0 {
							t.Fatalf("restored conversation %v needs reprocessing: %v", tokens, s.remaining)
						}
						s.close()
					}
				})
			})
		})
	}
}

func TestCheckpointIdleAfterDiskEviction(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, removal := range []string{"none", "budget", "peer"} {
		t.Run(removal, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					r.checkpoints.completed(s)
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
					d := r.checkpoints.open(c)
					if len(d.saved) != 1 {
						t.Fatalf("saved %d checkpoints, want 1", len(d.saved))
					}
					switch removal {
					case "budget":
						d.store.limit = 1
						guard, err := d.store.lock(ctx)
						if err != nil {
							t.Fatal(err)
						}
						_, err = d.store.trim(ctx, 0, false)
						guard.Close()
						if err != nil {
							t.Fatal(err)
						}
					case "peer":
						if err := os.Remove(d.saved[0].file.Path()); err != nil {
							t.Fatal(err)
						}
					}
					r.checkpoints.idleAge = 0
					mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
					want := 3
					if removal == "none" {
						want = 0
					}
					if got := c.minCacheOffset(); got != want {
						t.Fatalf("idle cache contains %d tokens, want %d after %s removal", got, want, removal)
					}
				})
			})
		})
	}
}

func TestCheckpointPressureReclaimsSavedIdle(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			var caches []*prefixCache
			for i := range 3 {
				c := newPrefixCache(checkpointTestCaches())
				defer c.close()
				caches = append(caches, c)
				s := c.beginScore([]int32{int32(i + 1), 20, 30}, nil)
				checkpointTestFeed(c.caches, s.remaining)
				s.close()
				r.checkpoints.completed(s)
				if i < 2 {
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
				}
			}
			// The first row is active, the second idle and saved, and the last
			// idle but not saved. Reclamation must select only the second row.
			// Match trimHistory: pending GPU cleanup must not satisfy the byte
			// target before reclaimSaved releases the intended victim.
			mlx.DefaultStream().Synchronize()
			if got := r.checkpoints.reclaimSaved(caches, caches[1:], nil, 1); got <= 0 {
				t.Fatalf("reclaiming saved idle state released %d bytes", got)
			}
			for i, want := range []int{3, 0, 3} {
				if got := caches[i].minCacheOffset(); got != want {
					t.Fatalf("cache %d contains %d tokens, want %d", i, got, want)
				}
			}
			d := r.checkpoints.open(caches[1])
			restore := d.restore(caches[1], []int32{2, 20, 30}, nil, 3, 0)
			if restore == nil {
				t.Fatal("pressure reclamation lost the durable checkpoint")
			}
			for {
				done, err := restore.step(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if done {
					break
				}
			}
			if err := restore.commit(); err != nil {
				t.Fatal(err)
			}
			if got := caches[1].caches[0].State()[0].AsType(mlx.DTypeInt32).Ints(); !slices.Equal(got, []int32{2, 20, 30}) {
				t.Fatalf("restored %v after pressure reclamation", got)
			}
		})
	})
}

func TestCheckpointRetentionPolicyReclaimsSavedIdle(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("adaptive retention is enabled on Metal")
		}
		r := &Runner{parallel: 2, checkpoints: testRunnerCheckpoints(cacheManifest, root)}
		defer r.checkpoints.close()
		scheduler := &batchScheduler{r: r, snapshotWorkspace: math.MaxInt64 / 2}
		defer func() {
			if scheduler.memory != nil {
				scheduler.memory.Close()
			}
			if scheduler.snapshotTimer != nil {
				scheduler.snapshotTimer.Stop()
			}
		}()
		for i := range 2 {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			session := c.beginScore([]int32{int32(i + 1), 20, 30}, nil)
			checkpointTestFeed(c.caches, session.remaining)
			session.close()
			r.checkpoints.completed(session)
			scheduler.slots = append(scheduler.slots, &batchSlot{cache: c})
		}
		if err := r.flushCheckpoints(ctx); err != nil {
			t.Fatal(err)
		}
		active, idle := scheduler.slots[0], scheduler.slots[1]
		active.request = &batchRequest{}
		saved := r.checkpoints.current(idle.cache).saved
		// Force a shortage through the workspace reserve, without allocating
		// memory or depending on host pressure. Only the idle row may be freed.
		scheduler.trimSnapshots(nil, -1)
		if active.cache.minCacheOffset() != 3 || idle.cache.minCacheOffset() != 0 {
			t.Fatal("retention policy did not preserve active state and reclaim idle state")
		}
		if r.checkpoints.current(idle.cache) != nil {
			t.Fatal("retention discarded history without releasing its saved checkpoint owner")
		}
		if _, err := os.Stat(saved); err != nil {
			t.Fatalf("retention removed the durable checkpoint: %v", err)
		}
	})
}

func TestCheckpointRetentionPressure(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, tc := range []struct {
		name       string
		pressure   discover.PressureLevel
		growth     int64
		shortfall  bool
		wantRetain bool
	}{
		{"normal", discover.PressureNormal, 0, false, true},
		{"warning", discover.PressureElevated, 1, false, true},
		{"critical", discover.PressureCritical, 0, false, false},
		{"physical shortfall", discover.PressureNormal, 0, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
				defer r.checkpoints.close()
				var caches []*prefixCache
				for i := range 2 {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{int32(i + 1), 20, 30}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r.checkpoints.completed(s)
					caches = append(caches, c)
				}
				if err := r.flushCheckpoints(ctx); err != nil {
					t.Fatal(err)
				}
				// No allocator pool can satisfy the request instead of history.
				mlx.DefaultStream().Synchronize()
				mlx.ClearCache()
				margin := int64(1 << 30)
				if tc.shortfall {
					margin = -1
				}
				memory := discover.MemoryHeadroom{AvailableRAM: 1 << 30, FreeMemoryAboveTarget: &margin, Pressure: tc.pressure, ReclaimBytes: tc.growth}
				saved := r.checkpoints.current(caches[1]).saved
				trimHistory(r.checkpoints, caches, caches[1:], nil, memory, 0)
				if caches[0].minCacheOffset() != 3 {
					t.Fatal("pressure discarded active state")
				}
				want := 0
				if tc.wantRetain {
					want = 3
				}
				if got := caches[1].minCacheOffset(); got != want {
					t.Fatalf("idle cache contains %d tokens, want %d", got, want)
				}
				if _, err := os.Stat(saved); err != nil {
					t.Fatalf("reclamation lost the disk checkpoint: %v", err)
				}
			})
		})
	}
}

func TestCheckpointWarningPrunesOldHistory(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := nativeRetentionHistory()
		defer c.close()
		r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
		defer r.checkpoints.close()
		r.checkpoints.completed(&cacheSession{cache: c})
		if err := r.flushCheckpoints(ctx); err != nil {
			t.Fatal(err)
		}
		reply := c.activePath[3]
		mlx.DefaultStream().Synchronize()
		mlx.ClearCache()
		memory := discover.MemoryHeadroom{AvailableRAM: 1 << 30, Pressure: discover.PressureElevated, ReclaimBytes: 1}
		for round := range 3 {
			trimHistory(r.checkpoints, []*prefixCache{c}, []*prefixCache{c}, nil, memory, 0)
			// Compaction may reuse the old node to hold the surviving prompt.
			if len(c.activePath) != 3 || c.activePath[1].endOffset != 8 || c.activePath[2] != reply || c.minCacheOffset() != 12 {
				t.Fatalf("round %d: warning did not prune old history while retaining the latest prompt and reply", round)
			}
		}
		s := c.beginScore([]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, nil)
		defer s.close()
		if len(s.remaining) != 0 {
			t.Fatal("warning lost resident reuse for the next turn")
		}
	})
}

func TestCheckpointCriticalPressureWithoutDisk(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		active, idle := nativeRetentionHistory(), nativeRetentionHistory()
		defer active.close()
		defer idle.close()
		memory := discover.MemoryHeadroom{AvailableRAM: 1 << 30, Pressure: discover.PressureCritical}
		trimHistory(nil, []*prefixCache{active, idle}, []*prefixCache{idle}, nil, memory, 0)
		if active.minCacheOffset() != 12 || idle.minCacheOffset() != 0 {
			t.Fatal("critical pressure did not release idle state while preserving active state")
		}
	})
}

func TestCheckpointPressureDrainsPending(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, disk := range []string{"available", "locked", "full"} {
		t.Run(disk, func(t *testing.T) {
			root := t.TempDir()
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					s := c.beginScore([]int32{1, 2, 3}, nil)
					checkpointTestFeed(c.caches, s.remaining)
					s.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					r.checkpoints.completed(s)
					d := r.checkpoints.open(c)
					r.checkpoints.current(c).writeAfter = time.Now().Add(time.Hour)
					if disk == "locked" {
						guard, err := d.store.lock(ctx)
						if err != nil {
							t.Fatal(err)
						}
						defer guard.Close()
					} else if disk == "full" {
						d.store.limit = 1
					}
					drainCtx := ctx
					if disk == "locked" {
						var stop context.CancelFunc
						drainCtx, stop = context.WithTimeout(ctx, 100*time.Millisecond)
						defer stop()
					}
					ready := r.checkpoints.finishPending(drainCtx, []*prefixCache{c}, []*prefixCache{c}, nil)
					if disk == "full" && drainCtx.Err() != nil {
						t.Fatal("failed save waited for a completion that cannot arrive")
					}
					mlx.DefaultStream().Synchronize()
					released := r.checkpoints.reclaimSaved([]*prefixCache{c}, []*prefixCache{c}, nil, 1)
					if ready != (released > 0) {
						t.Fatal("pending completion did not identify reclaimable state")
					}
					if disk == "available" {
						if released <= 0 || c.minCacheOffset() != 0 || len(d.saved) != 1 {
							t.Fatalf("drain lost state: released=%d live=%d saved=%d", released, c.minCacheOffset(), len(d.saved))
						}
					} else if released != 0 || c.minCacheOffset() != 3 || len(d.saved) != 0 {
						t.Fatalf("failed drain changed state: released=%d live=%d saved=%d", released, c.minCacheOffset(), len(d.saved))
					}
				})
			})
		})
	}
}

func TestCheckpointReclamationWaitsForReply(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			tokens := []int32{1, 2, 3, 4, 5, 6, 7}
			s := c.beginScore(tokens, nil)
			s.schedulePrefillSnapshots([]int{4})
			checkpointTestFeed(c.caches, s.remaining)
			s.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			r.checkpoints.completed(s)
			d := r.checkpoints.open(c)
			r.checkpoints.current(c).writeAfter = time.Time{}
			for len(d.saved) == 0 {
				mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
				if len(d.saved) > 0 {
					break
				}
				select {
				case <-r.checkpoints.wake():
				case <-r.checkpoints.timer():
				case <-ctx.Done():
					t.Fatal("prompt checkpoint did not finish")
				}
			}
			if len(d.saved) != 1 || len(d.saved[0].record.Keys) != 4 {
				t.Fatal("fixture did not stop after saving only the prompt")
			}
			mlx.DefaultStream().Synchronize()
			if got := r.checkpoints.reclaimSaved([]*prefixCache{c}, []*prefixCache{c}, nil, 1); got != 0 || c.minCacheOffset() != len(tokens) {
				t.Fatalf("prompt checkpoint allowed reclaiming an unsaved reply: released=%d, live=%d", got, c.minCacheOffset())
			}

			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			mlx.DefaultStream().Synchronize()
			if got := r.checkpoints.reclaimSaved([]*prefixCache{c}, []*prefixCache{c}, nil, 1); got <= 0 || c.minCacheOffset() != 0 {
				t.Fatalf("complete checkpoint was not reclaimed: released=%d, live=%d", got, c.minCacheOffset())
			}
			restore := d.restore(c, tokens, nil, len(tokens), 0)
			if restore == nil {
				t.Fatal("reclamation lost the completed reply")
			}
			for {
				done, err := restore.step(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if done {
					break
				}
			}
			if err := restore.commit(); err != nil {
				t.Fatal(err)
			}
			if got := c.caches[0].State()[0].AsType(mlx.DTypeInt32).Ints(); !slices.Equal(got, tokens) {
				t.Fatalf("restored %v, want prompt and reply %v", got, tokens)
			}
		})
	})
}

func TestCheckpointCoalescesCompletedRequests(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			for n := 3; n <= 5; n++ {
				s := c.beginScore([]int32{1, 2, 3, 4, 5}[:n], nil)
				checkpointTestFeed(c.caches, s.remaining)
				s.close()
				r.checkpoints.completed(s)
				q := r.checkpoints.current(c)
				if q.writeAfter.Sub(q.used) != checkpointWriteDelay {
					t.Fatal("completion did not schedule a deferred write")
				}
				// Model agent turns ten seconds apart without sleeping. Even with
				// that pause, the next turn should supersede the previous save.
				q.used = time.Now().Add(-10 * time.Second)
				q.writeAfter = q.used.Add(checkpointWriteDelay)
				mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
				if q.store.job != nil || len(q.store.saved) != 0 {
					t.Fatal("request burst started an obsolete write")
				}
			}
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			d := r.checkpoints.open(c)
			if len(d.saved) != 1 || !slices.Equal(d.saved[0].record.Keys, c.key([]uint32{1, 2, 3, 4, 5})) {
				t.Fatal("unload did not bypass coalescing and save the latest request")
			}
			repeat := c.beginScore([]int32{1, 2, 3, 4, 5}, nil)
			repeat.close()
			r.checkpoints.completed(repeat)
			r.checkpoints.current(c).writeAfter = time.Now().Add(time.Hour)
			mlx.Scoped(func() { maintainTestCheckpoints(r.checkpoints) })
			mlx.DefaultStream().Synchronize()
			if got := r.checkpoints.reclaimSaved([]*prefixCache{c}, []*prefixCache{c}, nil, 1); got <= 0 {
				t.Fatal("coalescing delayed reclamation of an already durable checkpoint")
			}
		})
	})
}

func TestCheckpointPreservesSwitchedConversations(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, phase := range []string{"queued", "writing", "compacted", "writing-compacted"} {
		t.Run(phase, func(t *testing.T) {
			ctx := t.Context()
			root := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.Scoped(func() {
					c := newPrefixCache(checkpointTestCaches())
					defer c.close()
					r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
					defer r.checkpoints.close()
					conversations := [][]int32{{1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 40, 50, 60, 70}}
					var unlock func()
					for i, tokens := range conversations {
						s := c.beginScore(tokens, nil)
						s.schedulePrefillSnapshots([]int{4})
						checkpointTestFeed(c.caches, s.remaining)
						s.close()
						r.checkpoints.completed(s)
						if i == 0 && (phase == "writing" || phase == "writing-compacted") {
							q := r.checkpoints.current(c)
							guard, err := q.store.store.lock(ctx)
							if err != nil {
								t.Fatal(err)
							}
							defer guard.Close()
							unlock = func() { _ = guard.Close() }
							q.writeAfter = time.Time{}
						}
						// A different conversation takes the slot before the write delay.
						mlx.Scoped(func() { r.checkpoints.maintain(nil) })
					}
					if phase == "compacted" || phase == "writing-compacted" {
						q := r.checkpoints.pending[0]
						parent := q.tip.parent
						c.evictNode(parent)
						if q.tip.parent != nil || !hasAllSnapshots(parent, c.caches) {
							t.Fatal("fixture must detach the old reply while retaining its full state")
						}
					}
					if unlock != nil {
						unlock()
					}
					if err := r.flushCheckpoints(ctx); err != nil {
						t.Fatal(err)
					}
					r.checkpoints.close()
					r.checkpoints = testRunnerCheckpoints(cacheManifest, root)
					defer r.checkpoints.close()
					c.close()
					d := r.checkpoints.open(c)
					if d == nil {
						t.Fatal("could not reopen saved checkpoints")
					}
					for _, tokens := range conversations {
						p := d.restore(c, tokens, nil, len(tokens), 0)
						if p == nil {
							t.Fatalf("slot reuse dropped the pending checkpoint for %v", tokens)
						}
						if _, err := p.stepAll(ctx); err != nil {
							t.Fatal(err)
						}
						if err := p.commit(); err != nil {
							t.Fatal(err)
						}
						fresh := checkpointTestCaches()
						checkpointTestFeed(fresh, tokens)
						for i, layer := range c.caches {
							if layer == nil {
								continue
							}
							for j, a := range layer.State() {
								if !slices.Equal(a.Floats(), fresh[i].State()[j].Floats()) {
									t.Fatalf("conversation %v: layer %d array %d differs from recomputation", tokens, i, j)
								}
							}
							fresh[i].Free()
						}
						c.close()
					}
				})
			})
		})
	}
}

func TestCheckpointAlreadySavedDoesNotWaitForIO(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	root := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
			defer r.checkpoints.close()
			tokens := []int32{1, 2, 3, 4, 5, 6, 7}
			s := c.beginScore(tokens, nil)
			s.schedulePrefillSnapshots([]int{4})
			checkpointTestFeed(c.caches, s.remaining)
			s.close()
			r.checkpoints.completed(s)
			if err := r.flushCheckpoints(ctx); err != nil {
				t.Fatal(err)
			}
			d := r.checkpoints.open(c)
			if len(d.saved) != 2 {
				t.Fatal("fixture needs saved prompt and reply checkpoints")
			}
			s = c.beginScore(tokens, nil)
			s.close()
			r.checkpoints.completed(s)
			q := r.checkpoints.current(c)
			if len(q.nodes) != 2 {
				t.Fatal("repeat must consider both saved checkpoints")
			}
			// Drain the request-completion notification, then advance once. There
			// is no file operation whose completion could wake a second round.
			<-r.checkpoints.ready
			mlx.Scoped(func() { r.checkpoints.maintain(nil) })
			if len(q.nodes) != 0 || d.job != nil || !q.canRelease() {
				t.Fatal("already-saved prompt and reply did not finish in one round")
			}
			select {
			case <-r.checkpoints.ready:
				t.Fatal("already-saved checkpoints queued an artificial I/O wakeup")
			default:
			}
		})
	})
}

func TestCheckpointPendingSavesYieldToEviction(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, cacheManifest := cacheTestModel(t)
	for _, all := range []bool{false, true} {
		t.Run(fmt.Sprintf("all=%v", all), func(t *testing.T) {
			ctx := t.Context()
			root := t.TempDir()
			mlxtest.Run(t, func(t *mlxtest.T) {
				mlx.DefaultStream().Synchronize()
				mlx.ClearCache()
				before := mlx.ActiveMemory()
				c := newPrefixCache(checkpointTestCaches())
				defer c.close()
				r := &Runner{checkpoints: testRunnerCheckpoints(cacheManifest, root)}
				defer r.checkpoints.close()
				for _, token := range []int32{1, 2} {
					mlx.Scoped(func() {
						s := c.beginScore([]int32{token, 20, 30}, nil)
						checkpointTestFeed(c.caches, s.remaining)
						s.close()
						r.checkpoints.completed(s)
					})
				}
				if len(r.checkpoints.pending) != 2 {
					t.Fatal("fixture needs two pending conversations")
				}
				want := 1
				if all {
					c.close()
					want = 0
					// Request close submits asynchronous evaluation. Its graph is
					// allowed to own buffers until completion, independently of saves.
					mlx.DefaultStream().Synchronize()
					mlx.ClearCache()
					if got := mlx.ActiveMemory(); got > before {
						t.Fatalf("pending saves retained %d bytes after the cache closed", got-before)
					}
				} else {
					c.evictNode(r.checkpoints.pending[0].tip)
				}
				mlx.Scoped(func() { r.checkpoints.maintain(nil) })
				if got := len(r.checkpoints.pending); got != want {
					t.Fatalf("pending after eviction = %d, want %d", got, want)
				}
				if err := r.flushCheckpoints(ctx); err != nil {
					t.Fatal(err)
				}
				if got := len(r.checkpoints.open(c).saved); got != want {
					t.Fatalf("saved after eviction = %d, want %d", got, want)
				}
			})
		})
	}
}

func maintainTestCheckpoints(p *runnerCheckpoints) {
	var slots []*prefixCache
	for _, q := range p.pending {
		if !slices.Contains(slots, q.cache) {
			slots = append(slots, q.cache)
		}
	}
	p.release(slots, p.maintain(slots))
}

// stepOneLayer makes each scheduler step restore a single layer, so a test can
// observe a partial restore.
func stepOneLayer(t *testing.T) {
	budget := restoreStepBudget
	restoreStepBudget = 0
	t.Cleanup(func() { restoreStepBudget = budget })
}

func TestCheckpointRestoreStepBudget(t *testing.T) {
	// A generous budget keeps the test independent of machine speed.
	budget := restoreStepBudget
	restoreStepBudget = time.Hour
	t.Cleanup(func() { restoreStepBudget = budget })
	root := t.TempDir()
	ctx := t.Context()
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			c := newPrefixCache(checkpointTestCaches())
			defer c.close()
			session := c.beginScore([]int32{1, 2, 3}, nil)
			checkpointTestFeed(c.caches, session.remaining)
			session.close()
			store, err := openCacheDiskStore(ctx, root, cacheTestNamespace("restore-budget"), 0, checkpointDiskTTL)
			if err != nil {
				t.Fatal(err)
			}
			d, err := openCheckpointCache(ctx, store, "restore-budget", c.caches, make(chan struct{}, 1))
			if err != nil {
				t.Fatal(err)
			}
			defer d.close()
			if err := d.start(c, c.activePath[len(c.activePath)-1], nil); err != nil {
				t.Fatal(err)
			}
			if err := drainCheckpoint(t, d); err != nil {
				t.Fatal(err)
			}
			c.close()
			p := d.restore(c, []int32{1, 2, 3, 4}, nil, 3, 0)
			if p == nil {
				t.Fatal("saved checkpoint unavailable")
			}
			defer p.close(false)
			scheduler := &batchScheduler{r: &Runner{}}
			slot := &batchSlot{cache: c, request: &batchRequest{request: request{Ctx: ctx, Tokens: []int32{1, 2, 3, 4}}, restore: p}}
			scheduler.slots = []*batchSlot{slot}
			// A restore that fits the budget completes in one step, without
			// yielding after each layer.
			if event, done := scheduler.restoreProgress(slot); !done || !event.Restored {
				t.Fatalf("small restore yielded: done=%v, event=%+v", done, event)
			}
		})
	})
}
