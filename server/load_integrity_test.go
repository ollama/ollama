package server

import (
	"bytes"
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

// TestScheduleRunnerRejectsCorruptModelBlob verifies that serving a model whose
// blob no longer matches its digest fails at load instead of feeding corrupted
// weights to the runner.
func TestScheduleRunnerRejectsCorruptModelBlob(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5*time.Second)
	defer done()
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	_, digest := createBinFile(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*gguftest.Tensor{
		{Name: "blk.0.attn.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Type: gguf.TensorTypeF32, Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})

	modelLayer, err := manifest.NewLayerFromLayer(digest, manifest.MediaTypeImageModel, "")
	require.NoError(t, err)
	configLayer, err := createConfigLayer(model.ConfigV2{
		ModelFormat:   "gguf",
		ModelFamily:   "llama",
		ModelFamilies: []string{"llama"},
		Capabilities:  []string{string(model.CapabilityCompletion)},
	})
	require.NoError(t, err)

	name := model.ParseName("corrupt-load")
	require.NoError(t, manifest.WriteManifest(name, *configLayer, []manifest.Layer{modelLayer}))

	// Flip a byte in the tensor payload while preserving the file size and the
	// manifest, which is the corruption described in the report.
	blobPath, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	f, err := os.OpenFile(blobPath, os.O_RDWR, 0)
	require.NoError(t, err)
	info, err := f.Stat()
	require.NoError(t, err)
	last := make([]byte, 1)
	_, err = f.ReadAt(last, info.Size()-1)
	require.NoError(t, err)
	last[0] ^= 0xff
	_, err = f.WriteAt(last, info.Size()-1)
	require.NoError(t, err)
	require.NoError(t, f.Close())

	s := &Server{sched: InitScheduler(ctx)}
	s.sched.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }
	s.sched.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	s.sched.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
		t.Error("runner started with corrupted model blob")
		return &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}, nil
	}
	go s.sched.Run(ctx)

	_, _, _, err = s.scheduleRunner(ctx, name.String(), "", []model.Capability{model.CapabilityCompletion}, nil, nil, nil)
	if err == nil {
		t.Fatal("scheduleRunner succeeded with corrupted model blob; want digest mismatch")
	}
	if !errors.Is(err, errDigestMismatch) {
		t.Fatalf("scheduleRunner error = %v, want errDigestMismatch", err)
	}
}
