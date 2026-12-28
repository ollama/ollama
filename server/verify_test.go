package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func writeTestBlob(t *testing.T, dir string, data []byte) (string, string) {
	t.Helper()
	sum := sha256.Sum256(data)
	digest := fmt.Sprintf("sha256:%x", sum)
	path := filepath.Join(dir, fmt.Sprintf("sha256-%x", sum))
	require.NoError(t, os.WriteFile(path, data, 0o644))
	return path, digest
}

func writeValidGGUFBlob(t *testing.T, dir string) (string, string, []byte) {
	t.Helper()
	srcPath, _ := createBinFile(t, gguftest.KV{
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
		{Name: "blk.0.attn.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
		{Name: "output.weight", Type: gguf.TensorTypeF32, Offset: 0, Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
	})
	data, err := os.ReadFile(srcPath)
	require.NoError(t, err)
	path, digest := writeTestBlob(t, dir, data)
	return path, digest, data
}

func TestDigestFromBlobPath(t *testing.T) {
	hex := "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515"
	upper := "C5396E06AF294BD101B30DCE59131A76D2B773E76950ACC870EDA801D3AB0515"

	cases := []struct {
		name   string
		path   string
		want   string
		wantOK bool
	}{
		{name: "valid blob", path: filepath.Join("/models/blobs", "sha256-"+hex), want: "sha256:" + hex, wantOK: true},
		{name: "valid uppercase blob", path: filepath.Join("/models/blobs", "sha256-"+upper), want: "sha256:" + upper, wantOK: true},
		{name: "non-blob gguf", path: "/tmp/model.gguf", want: "", wantOK: false},
		{name: "wrong prefix", path: "/models/blobs/sha512-" + hex, want: "", wantOK: false},
		{name: "truncated digest", path: "/models/blobs/sha256-deadbeef", want: "", wantOK: false},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := digestFromBlobPath(tt.path)
			require.Equal(t, tt.wantOK, ok)
			require.Equal(t, tt.want, got)
		})
	}
}

func TestBlobVerifierValidAndCorruptedSameSize(t *testing.T) {
	dir := t.TempDir()
	data := bytes.Repeat([]byte("A"), 4096)
	path, digest := writeTestBlob(t, dir, data)

	var v blobVerifier
	require.NoError(t, v.verifyBlobFile(context.Background(), path, digest))

	// Flip bytes without changing file size (reproduces issue #20349).
	corrupted := bytes.Clone(data)
	corrupted[2048] ^= 0xff
	corrupted[2049] ^= 0xff
	require.Equal(t, len(data), len(corrupted))

	require.NoError(t, os.WriteFile(path, corrupted, 0o644))
	future := time.Now().Add(2 * time.Second)
	require.NoError(t, os.Chtimes(path, future, future))

	err := v.verifyBlobFile(context.Background(), path, digest)
	require.ErrorIs(t, err, errDigestMismatch)
	require.Contains(t, err.Error(), path)
	require.Contains(t, err.Error(), digest)

	// Mismatch must have evicted the previously cached entry.
	require.Empty(t, v.cache)
}

func TestBlobVerifierMissingFileReturnsError(t *testing.T) {
	var v blobVerifier
	missing := filepath.Join(t.TempDir(), "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515")
	err := v.verifyBlobFile(context.Background(), missing, "sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515")
	require.ErrorIs(t, err, os.ErrNotExist)
}

func TestBlobVerifierContextCanceled(t *testing.T) {
	dir := t.TempDir()
	path, digest := writeTestBlob(t, dir, []byte("hello world"))

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	var v blobVerifier
	err := v.verifyBlobFile(ctx, path, digest)
	require.ErrorIs(t, err, context.Canceled)
}

func TestBlobVerifierCacheHitAndInvalidation(t *testing.T) {
	dir := t.TempDir()
	data := []byte("original-blob-data")
	path, digest := writeTestBlob(t, dir, data)

	var v blobVerifier
	require.NoError(t, v.verifyBlobFile(context.Background(), path, digest))

	info, err := os.Stat(path)
	require.NoError(t, err)
	origMod := info.ModTime()

	// Overwrite with same size and restore original modTime: cache hit skips re-hash.
	corruptedSameSize := bytes.Repeat([]byte("X"), len(data))
	require.NoError(t, os.WriteFile(path, corruptedSameSize, 0o644))
	require.NoError(t, os.Chtimes(path, origMod, origMod))
	require.NoError(t, v.verifyBlobFile(context.Background(), path, digest))

	// Advancing modTime invalidates cache and detects corruption.
	newMod := origMod.Add(time.Second)
	require.NoError(t, os.Chtimes(path, newMod, newMod))
	err = v.verifyBlobFile(context.Background(), path, digest)
	require.ErrorIs(t, err, errDigestMismatch)

	// Re-cache valid blob, then change size while keeping original modTime.
	require.NoError(t, os.WriteFile(path, data, 0o644))
	require.NoError(t, os.Chtimes(path, origMod, origMod))
	require.NoError(t, v.verifyBlobFile(context.Background(), path, digest))

	require.NoError(t, os.WriteFile(path, append(bytes.Clone(data), '!'), 0o644))
	require.NoError(t, os.Chtimes(path, origMod, origMod))
	err = v.verifyBlobFile(context.Background(), path, digest)
	require.ErrorIs(t, err, errDigestMismatch)
}

func TestModelBlobRefsAllFieldsAndDedup(t *testing.T) {
	dir := t.TempDir()
	modelPath, modelDigest := writeTestBlob(t, dir, []byte("model"))
	shardPath, shardDigest := writeTestBlob(t, dir, []byte("shard"))
	draftPath, draftDigest := writeTestBlob(t, dir, []byte("draft"))
	draftShardPath, draftShardDigest := writeTestBlob(t, dir, []byte("draft-shard"))
	adapterPath, adapterDigest := writeTestBlob(t, dir, []byte("adapter"))
	projectorPath, projectorDigest := writeTestBlob(t, dir, []byte("projector"))

	m := &Model{
		ModelPath:       modelPath,
		ModelShardPaths: []string{shardPath, modelPath}, // duplicate
		DraftPath:       draftPath,
		DraftShardPaths: []string{draftShardPath},
		AdapterPaths:    []string{adapterPath, filepath.Join(dir, "local-adapter.gguf")},
		ProjectorPaths:  []string{projectorPath},
	}

	refs, err := modelBlobRefs(m)
	require.NoError(t, err)
	require.Equal(t, []blobRef{
		{path: filepath.Clean(modelPath), digest: modelDigest},
		{path: filepath.Clean(shardPath), digest: shardDigest},
		{path: filepath.Clean(draftPath), digest: draftDigest},
		{path: filepath.Clean(draftShardPath), digest: draftShardDigest},
		{path: filepath.Clean(adapterPath), digest: adapterDigest},
		{path: filepath.Clean(projectorPath), digest: projectorDigest},
	}, refs)
}

func TestBlobVerifierMLXManifestTensors(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	tensorData := []byte("safetensors-weight-bytes")
	layer, err := manifest.NewLayer(bytes.NewReader(tensorData), manifest.MediaTypeImageTensor)
	require.NoError(t, err)

	n := model.ParseName("example/mlx-verify:latest")
	require.NoError(t, manifest.WriteManifest(n, manifest.Layer{}, []manifest.Layer{layer}))

	m := &Model{
		Name:   n.String(),
		Config: model.ConfigV2{ModelFormat: manifest.FormatSafetensors},
	}

	var v blobVerifier
	require.NoError(t, v.verifyModel(context.Background(), m))

	// Flip a byte in the tensor blob without changing its size.
	blobPath, err := manifest.BlobsPath(layer.Digest)
	require.NoError(t, err)
	corrupted := bytes.Clone(tensorData)
	corrupted[0] ^= 0xff
	require.NoError(t, os.WriteFile(blobPath, corrupted, 0o644))
	future := time.Now().Add(2 * time.Second)
	require.NoError(t, os.Chtimes(blobPath, future, future))

	err = v.verifyModel(context.Background(), m)
	require.ErrorIs(t, err, errDigestMismatch)
}

func TestSchedLoadVerifyModels(t *testing.T) {
	dir := t.TempDir()
	modelPath, modelDigest, modelData := writeValidGGUFBlob(t, dir)
	adapterData := []byte("adapter-bytes")
	adapterPath, _ := writeTestBlob(t, dir, adapterData)

	newReq := func(ctx context.Context, m *Model) *LlmRequest {
		return &LlmRequest{
			ctx:             ctx,
			model:           m,
			opts:            api.DefaultOptions(),
			successCh:       make(chan *runnerRef, 1),
			errCh:           make(chan error, 1),
			sessionDuration: &api.Duration{Duration: time.Second},
		}
	}

	t.Run("disabled by default allows load", func(t *testing.T) {
		t.Setenv("OLLAMA_VERIFY_MODELS", "")
		// Flip the last tensor byte (leaves GGUF header parseable, reproducing
		// silent corruption on load when verification is disabled).
		corruptDir := t.TempDir()
		corruptData := bytes.Clone(modelData)
		corruptData[len(corruptData)-1] ^= 0xff
		corruptBlob := filepath.Join(corruptDir, filepath.Base(modelPath))
		require.NoError(t, os.WriteFile(corruptBlob, corruptData, 0o644))

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		s := InitScheduler(ctx)
		called := false
		s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
			called = true
			return nil, errors.New("stop")
		}
		req := newReq(ctx, &Model{ModelPath: corruptBlob})
		s.load(req, ml.SystemInfo{}, nil, false)
		err := <-req.errCh
		require.True(t, called)
		require.False(t, errors.Is(err, errDigestMismatch))
	})

	t.Run("enabled skips re-verification on retry once blobsVerified is set", func(t *testing.T) {
		t.Setenv("OLLAMA_VERIFY_MODELS", "1")
		corruptDir := t.TempDir()
		corruptData := bytes.Clone(modelData)
		corruptData[len(corruptData)-1] ^= 0xff
		corruptBlob := filepath.Join(corruptDir, filepath.Base(modelPath))
		require.NoError(t, os.WriteFile(corruptBlob, corruptData, 0o644))

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		s := InitScheduler(ctx)
		called := false
		s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
			called = true
			return &mockLlm{modelPath: corruptBlob, vramByGPU: map[ml.DeviceID]uint64{}}, nil
		}
		req := newReq(ctx, &Model{ShortName: "retry:test", ModelPath: corruptBlob})
		req.blobsVerified = true
		retry := s.load(req, ml.SystemInfo{}, nil, false)
		require.False(t, retry)
		require.True(t, called)
	})

	t.Run("enabled rejects corrupted blob before loading", func(t *testing.T) {
		t.Setenv("OLLAMA_VERIFY_MODELS", "1")
		corruptDir := t.TempDir()
		corruptData := bytes.Clone(modelData)
		corruptData[len(corruptData)/2] ^= 0xff
		corruptBlob := filepath.Join(corruptDir, filepath.Base(modelPath))
		require.NoError(t, os.WriteFile(corruptBlob, corruptData, 0o644))

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		s := InitScheduler(ctx)
		called := false
		s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
			called = true
			return &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}, nil
		}

		req := newReq(ctx, &Model{ShortName: "corrupt:test", ModelPath: corruptBlob})
		retry := s.load(req, ml.SystemInfo{}, nil, false)
		require.False(t, retry)
		require.False(t, called)
		require.False(t, req.blobsVerified)

		err := <-req.errCh
		require.ErrorIs(t, err, errDigestMismatch)
		require.Contains(t, err.Error(), modelDigest)

		s.loadedMu.Lock()
		require.Empty(t, s.loaded)
		s.loadedMu.Unlock()
	})

	t.Run("enabled rejects corrupted adapter blob", func(t *testing.T) {
		t.Setenv("OLLAMA_VERIFY_MODELS", "1")
		corruptDir := t.TempDir()
		corruptAdapter := filepath.Join(corruptDir, filepath.Base(adapterPath))
		bad := bytes.Clone(adapterData)
		bad[0] ^= 0xff
		require.NoError(t, os.WriteFile(corruptAdapter, bad, 0o644))

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		s := InitScheduler(ctx)
		called := false
		s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
			called = true
			return &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}, nil
		}

		req := newReq(ctx, &Model{
			ShortName:    "adapter:test",
			ModelPath:    modelPath,
			AdapterPaths: []string{corruptAdapter},
		})
		retry := s.load(req, ml.SystemInfo{}, nil, false)
		require.False(t, retry)
		require.False(t, called)
		require.ErrorIs(t, <-req.errCh, errDigestMismatch)
	})

	t.Run("enabled allows valid blob and sets blobsVerified", func(t *testing.T) {
		t.Setenv("OLLAMA_VERIFY_MODELS", "1")

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		s := InitScheduler(ctx)
		s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
			return &mockLlm{modelPath: model, vramByGPU: map[ml.DeviceID]uint64{}}, nil
		}

		req := newReq(ctx, &Model{ShortName: "valid:test", ModelPath: modelPath})
		retry := s.load(req, ml.SystemInfo{}, nil, false)
		require.False(t, retry)
		require.True(t, req.blobsVerified)
		select {
		case err := <-req.errCh:
			require.NoError(t, err)
		case <-req.successCh:
		}
	})
}
