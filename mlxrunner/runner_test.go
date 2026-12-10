package mlxrunner

import (
	"context"
	"encoding/binary"
	"maps"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestRunnerWithoutCUDADevice(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.CUDAIsAvailable() {
			t.Skip("requires a CUDA build of MLX")
		}
	})

	if os.Getenv("CUDA_VISIBLE_DEVICES") == "-1" {
		err := run(t.Context(), "", "", 0, 0)
		if err == nil || !strings.Contains(err.Error(), "no CUDA device") {
			t.Fatalf("expected a missing CUDA device error before model load, got %v", err)
		}
		return
	}

	// CUDA reads device visibility on first use, so start a fresh process.
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$")
	cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES=-1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("runner without a CUDA device: %v\n%s", err, out)
	}
}

func TestRunnerShutdownWaitsForHandlers(t *testing.T) {
	worker := mlxtest.Worker(t)
	r := &Runner{mlxThread: worker}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := listener.Addr().String()
	listener.Close()
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	entered, canceled, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
	defer close(release)
	done := make(chan error, 1)
	go func() {
		done <- r.Run(context.WithoutCancel(ctx), ctx.Done(), host, port, http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			close(entered)
			<-req.Context().Done()
			close(canceled)
			// Preparation can still use model state after cancellation.
			<-release
		}))
	}()
	clientDone := make(chan struct{})
	go func() {
		defer close(clientDone)
		client := http.Client{Timeout: 5 * time.Second}
		for {
			resp, err := client.Get("http://" + addr)
			if resp != nil {
				resp.Body.Close()
			}
			if err == nil || ctx.Err() != nil {
				return
			}
			select {
			case <-entered:
				return
			case <-ctx.Done():
				return
			case <-time.After(10 * time.Millisecond):
			}
		}
	}()
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("handler did not start")
	}
	cancel()
	select {
	case <-canceled:
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown did not cancel the handler")
	}
	// Close has returned to the client, but the handler still owns model state.
	<-clientDone
	select {
	case err := <-done:
		t.Fatalf("runner returned before handler cleanup: %v", err)
	case <-time.After(50 * time.Millisecond):
		// Give Run a chance to return if its handler barrier is missing.
	}
	release <- struct{}{}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("runner did not finish shutdown")
	}
}

func TestLoadTensorsSkipsNamedTensors(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var data []*safetensors.TensorData
	for _, name := range []string{"skipped.weight", "skipped.weight.scale", "skipped.weight.global_scale", "target.weight", "draft.weight"} {
		data = append(data, safetensors.NewTensorDataFromBytes(name, "F32", []int32{1}, binary.LittleEndian.AppendUint32(nil, math.Float32bits(2))))
	}
	layer, err := manifest.NewLayer(safetensors.BuildPackedSafetensorsReader(data), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}
	root := &model.Root{Manifest: &manifest.Manifest{Layers: []manifest.Layer{layer, layer}}}
	for _, tc := range []struct {
		name string
		skip []string
		want []string
	}{
		{"all tensors", nil, []string{"draft.weight", "skipped.weight", "skipped.weight.global_scale", "skipped.weight_scale", "target.weight"}},
		{"skip named tensors", []string{"skipped.weight", "skipped.weight.scale", "skipped.weight.global_scale"}, []string{"draft.weight", "target.weight"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				tensors, err := loadTensorsFromManifest(root, tc.skip)
				if err != nil {
					t.Fatal(err)
				}
				if got := slices.Sorted(maps.Keys(tensors)); !slices.Equal(got, tc.want) {
					t.Fatalf("loaded tensors = %v, want %v", got, tc.want)
				}
				for name, arr := range tensors {
					if got := arr.Floats(); !slices.Equal(got, []float32{2}) {
						t.Errorf("%s = %v, want [2]", name, got)
					}
				}
			})
		})
	}
}

func TestRunnerCloseReleasesGenerationCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		activeMemory := func() int {
			mlx.DefaultStream().Synchronize()
			mlx.ClearCache()
			return mlx.ActiveMemory()
		}
		baseline := activeMemory()
		pc := newPrefixCache([]cache.Cache{cache.NewKVCache(), nil, cache.NewRotatingKVCache(4)})
		defer pc.close()
		r := &Runner{cache: pc}

		for _, inputs := range [][]int32{{1, 2, 3, 4}, {5, 6, 7, 8}} {
			mlx.Scoped(func() {
				session := pc.begin(inputs, nil)
				defer session.close()
				n := len(session.remaining)
				b := &batch.Batch{
					InputIDs:     mlx.FromValues(session.remaining, 1, n),
					SeqOffsets:   []int32{int32(pc.minCacheOffset())},
					SeqQueryLens: []int32{int32(n)},
				}
				keys := mlx.Zeros(mlx.DTypeFloat32, 1, 1, n, 8)
				values := mlx.Zeros(mlx.DTypeFloat32, 1, 1, n, 8)
				for _, kv := range pc.caches {
					if kv != nil {
						kv.(cache.Attention).Update(b, keys, values)
						mlx.Eval(kv.State()...)
					}
				}
			})
		}
		if pc.minCacheOffset() == 0 || pc.pagedOutBytes == 0 || activeMemory() <= baseline {
			t.Fatal("requests did not populate live and paged-out cache state")
		}

		r.Close()
		if r.cache != nil {
			t.Error("closed runner retains generation cache")
		}
		if pc.root != nil || len(pc.activePath) != 0 || pc.pagedOutBytes != 0 {
			t.Error("closed runner retains prefix snapshots")
		}
		for i, kv := range pc.caches {
			if kv != nil && kv.Offset() != 0 {
				t.Errorf("cache %d retains offset %d after close", i, kv.Offset())
			}
		}
		if got := activeMemory(); got != baseline {
			t.Errorf("close retained %d active bytes above baseline %d", got-baseline, baseline)
		}
		r.Close()
		if got := activeMemory(); got != baseline {
			t.Errorf("repeated close retained %d active bytes above baseline %d", got-baseline, baseline)
		}
	})
}

func TestRunnerCloseEmpty(t *testing.T) {
	for _, r := range []*Runner{{}, {cache: newPrefixCache(nil)}} {
		r.Close()
		r.Close()
		if r.cache != nil {
			t.Error("closed runner retains empty generation cache")
		}
	}
}

func TestRunnerStopWaitsForSchedulerRound(t *testing.T) {
	worker := mlxtest.Worker(t)
	r := &Runner{mlxThread: worker, Requests: make(chan queuedRequest)}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := listener.Addr().String()
	listener.Close()
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		t.Fatal(err)
	}
	stop := make(chan struct{})
	entered := make(chan context.Context, 1)
	release := make(chan struct{})
	defer close(release)
	done := make(chan error, 1)
	go func() {
		done <- r.Run(t.Context(), stop, host, port, http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			evaluation := &evaluationRequest{ctx: req.Context(), done: make(chan error, 1), open: func(*batchSlot, []*prefixCache) (*evaluationState, error) {
				entered <- req.Context()
				<-release
				return nil, context.Canceled
			}}
			r.Requests <- evaluation
			<-evaluation.done
		}))
	}()
	go func() {
		client := &http.Client{Timeout: 5 * time.Second}
		for t.Context().Err() == nil {
			resp, err := client.Get("http://" + addr)
			if resp != nil {
				resp.Body.Close()
			}
			if err == nil {
				return
			}
			select {
			case <-stop:
				return
			case <-time.After(10 * time.Millisecond):
			}
		}
	}()
	var requestCtx context.Context
	select {
	case requestCtx = <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("scheduler did not enter the round")
	}
	close(stop)
	if err := requestCtx.Err(); err != nil {
		t.Fatalf("local stop canceled the in-flight round: %v", err)
	}
	select {
	case err := <-done:
		t.Fatalf("runner returned before the round finished: %v", err)
	default:
	}
	release <- struct{}{}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("runner did not honor stop at the next round")
	}
}
