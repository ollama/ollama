package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/create"
	"github.com/ollama/ollama/fs/safetensors"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

func buildTestSafetensorsBytes(t *testing.T, tensors []*safetensors.TensorData) []byte {
	t.Helper()
	data, err := io.ReadAll(safetensors.BuildPackedSafetensorsReader(tensors))
	if err != nil {
		t.Fatalf("build safetensors bytes: %v", err)
	}
	return data
}

func setupHFDialRedirect(t *testing.T, routes map[string]string) {
	t.Helper()
	prev := testMakeRequestDialContext
	testMakeRequestDialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		host, _, err := net.SplitHostPort(addr)
		if err != nil {
			return nil, err
		}
		if target, ok := routes[strings.ToLower(host)]; ok {
			addr = target
		}
		return new(net.Dialer).DialContext(ctx, network, addr)
	}
	t.Cleanup(func() {
		testMakeRequestDialContext = prev
	})
}

func setupHFTestHooks(t *testing.T, runtimeErr error, forceValidation bool) *[]string {
	t.Helper()
	prevCheck := checkMLXRuntime
	prevVal := hfCreateValidationOptions
	prevMkdir := mkTempHFStagingDir

	var createdDirs []string
	var mu sync.Mutex

	checkMLXRuntime = func() error {
		return runtimeErr
	}
	hfCreateValidationOptions = func() create.MLXValidationOptions {
		if forceValidation {
			return create.MLXValidationOptions{
				Force:   true,
				Warning: func(string) {},
			}
		}
		return create.MLXValidationOptions{}
	}
	mkTempHFStagingDir = func() (string, error) {
		dir, err := os.MkdirTemp("", "ollama-pull-hf-test-*")
		if err != nil {
			return "", err
		}
		mu.Lock()
		createdDirs = append(createdDirs, dir)
		mu.Unlock()
		return dir, nil
	}

	t.Cleanup(func() {
		checkMLXRuntime = prevCheck
		hfCreateValidationOptions = prevVal
		mkTempHFStagingDir = prevMkdir
	})

	return &createdDirs
}

func TestPullModelHuggingFaceGGUFUsesOCIPath(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	_, ggufDigest := createBinFile(t, gguftest.KV{
		"general.architecture": "llama",
	}, nil)
	ggufPath, err := manifest.BlobsPath(ggufDigest)
	if err != nil {
		t.Fatal(err)
	}
	ggufBytes, err := os.ReadFile(ggufPath)
	if err != nil {
		t.Fatal(err)
	}

	configBytes := []byte(`{"model_format":"gguf","model_family":"llama"}`)
	configLayer, err := manifest.NewLayer(bytes.NewReader(configBytes), "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatal(err)
	}
	configDigest := configLayer.Digest

	var tsURL string
	var hfAPICalled atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/api/models/"):
			hfAPICalled.Store(true)
			http.Error(w, "should not call HF API for GGUF", http.StatusInternalServerError)
		case r.URL.Path == "/v2/bartowski/llama-gguf/manifests/Q4_K_M":
			w.Header().Set("Content-Type", manifest.MediaTypeManifest)
			fmt.Fprintf(w, `{
				"schemaVersion": 2,
				"mediaType": %q,
				"config": {"mediaType":"application/vnd.docker.container.image.v1+json","digest":%q,"size":%d},
				"layers": [{"mediaType":"application/vnd.ollama.image.model","digest":%q,"size":%d}]
			}`, manifest.MediaTypeManifest, configDigest, len(configBytes), ggufDigest, len(ggufBytes))
		case r.URL.Path == "/v2/bartowski/llama-gguf/blobs/"+configDigest:
			w.Header().Set("Content-Length", fmt.Sprintf("%d", len(configBytes)))
			if r.Method != http.MethodHead {
				w.Header().Set("Location", tsURL+"/raw/"+configDigest)
			}
		case r.URL.Path == "/v2/bartowski/llama-gguf/blobs/"+ggufDigest:
			w.Header().Set("Content-Length", fmt.Sprintf("%d", len(ggufBytes)))
			if r.Method != http.MethodHead {
				w.Header().Set("Location", tsURL+"/raw/"+ggufDigest)
			}
		case r.URL.Path == "/raw/"+configDigest:
			_, _ = w.Write(configBytes)
		case r.URL.Path == "/raw/"+ggufDigest:
			_, _ = w.Write(ggufBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()
	tsURL = ts.URL

	// Remove the locally created gguf blob so PullModel actually exercises the OCI download path,
	// while keeping configLayer cached so checkModelRequires skips transfer.Download's separate dialer.
	if err := os.Remove(ggufPath); err != nil {
		t.Fatal(err)
	}

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, err := net.SplitHostPort(srvAddr)
	if err != nil {
		t.Fatal(err)
	}
	setupHFDialRedirect(t, map[string]string{
		"hf.co": srvAddr,
	})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/bartowski/llama-gguf:Q4_K_M"
	if err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {}); err != nil {
		t.Fatalf("PullModel() error = %v", err)
	}
	if hfAPICalled.Load() {
		t.Fatal("HF Hub API was called for a GGUF repository")
	}

	m, err := GetModel(name)
	if err != nil {
		t.Fatalf("GetModel() error = %v", err)
	}
	if m.IsMLX() {
		t.Fatal("expected GGUF model, got MLX")
	}
}

func TestPullModelNonHuggingFace400DoesNotFallback(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	var apiCalled atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/") {
			apiCalled.Store(true)
		}
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, err := net.SplitHostPort(srvAddr)
	if err != nil {
		t.Fatal(err)
	}
	setupHFDialRedirect(t, map[string]string{
		"registry.example.com": srvAddr,
	})

	name := "http://" + net.JoinHostPort("registry.example.com", port) + "/org/repo:latest"
	err = PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil || !strings.Contains(err.Error(), "pull model manifest: 400:") {
		t.Fatalf("PullModel() error = %v, want pull model manifest 400 error", err)
	}
	if apiCalled.Load() {
		t.Fatal("HF fallback was triggered for non-HuggingFace host")
	}
}

func TestPullModelHuggingFaceMLXPrequantizedSuccess(t *testing.T) {
	cases := []struct {
		name         string
		host         string
		tag          string
		wantRevision string
	}{
		{
			name:         "hf.co default latest maps to main",
			host:         "hf.co",
			tag:          "",
			wantRevision: "main",
		},
		{
			name:         "huggingface.co explicit tag preserves revision",
			host:         "huggingface.co",
			tag:          "v1.2.0",
			wantRevision: "v1.2.0",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("HF_TOKEN", "hf_test_secret")

			stagedDirs := setupHFTestHooks(t, nil, true)

			configJSON := []byte(`{
				"architectures": ["Qwen3ForCausalLM"],
				"model_type": "qwen3",
				"hidden_size": 64,
				"num_hidden_layers": 1,
				"num_attention_heads": 2,
				"num_key_value_heads": 2,
				"vocab_size": 16,
				"torch_dtype": "bfloat16",
				"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
			}`)
			tokenizerJSON := []byte(`{"version":"1.0","model":{"type":"BPE"}}`)
			tokenizerConfigJSON := []byte(`{"bos_token":"<s>","eos_token":"</s>"}`)
			chatTemplate := []byte(`{{ messages[0].content }}`)
			indexJSON := []byte(`{
				"weight_map": {
					"model.embed_tokens.weight": "model-00001-of-00001.safetensors",
					"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
					"model.layers.0.self_attn.q_proj.scales": "model-00001-of-00001.safetensors",
					"model.layers.0.self_attn.q_proj.biases": "model-00001-of-00001.safetensors",
					"model.norm.weight": "model-00001-of-00001.safetensors"
				}
			}`)
			shardBytes := buildTestSafetensorsBytes(t, []*safetensors.TensorData{
				safetensors.NewTensorDataFromBytes("model.embed_tokens.weight", "BF16", []int32{16, 64}, make([]byte, 16*64*2)),
				safetensors.NewTensorDataFromBytes("model.layers.0.self_attn.q_proj.weight", "U32", []int32{64, 8}, make([]byte, 64*8*4)),
				safetensors.NewTensorDataFromBytes("model.layers.0.self_attn.q_proj.scales", "BF16", []int32{64, 1}, make([]byte, 64*2)),
				safetensors.NewTensorDataFromBytes("model.layers.0.self_attn.q_proj.biases", "BF16", []int32{64, 1}, make([]byte, 64*2)),
				safetensors.NewTensorDataFromBytes("model.norm.weight", "BF16", []int32{64}, make([]byte, 64*2)),
			})
			shardSum := sha256.Sum256(shardBytes)
			shardOID := hex.EncodeToString(shardSum[:])

			var cdnAuthHeaders []string
			var hfAuthHeaders []string
			var ignoredRequested atomic.Bool
			var mu sync.Mutex

			cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				cdnAuthHeaders = append(cdnAuthHeaders, r.Header.Get("Authorization"))
				mu.Unlock()
				if r.URL.Path != "/cas/shard-1" {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Length", fmt.Sprintf("%d", len(shardBytes)))
				_, _ = w.Write(shardBytes)
			}))
			defer cdn.Close()

			cdnAddr := strings.TrimPrefix(cdn.URL, "http://")
			_, cdnPort, err := net.SplitHostPort(cdnAddr)
			if err != nil {
				t.Fatal(err)
			}

			hf := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if !strings.HasPrefix(r.URL.Path, "/v2/") {
					mu.Lock()
					hfAuthHeaders = append(hfAuthHeaders, r.Header.Get("Authorization"))
					mu.Unlock()
				}

				ociTag := "latest"
				if tc.tag != "" {
					ociTag = tc.tag
				}
				resolvePrefix := fmt.Sprintf("/mlx-community/qwen3-mlx/resolve/%s/", tc.wantRevision)

				switch r.URL.Path {
				case "/v2/mlx-community/qwen3-mlx/manifests/" + ociTag:
					w.WriteHeader(http.StatusBadRequest)
					_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
				case "/api/models/mlx-community/qwen3-mlx/tree/" + tc.wantRevision:
					entries := []hfTreeEntry{
						{Type: "file", Path: "README.md", Size: 100},
						{Type: "file", Path: "config.json", Size: int64(len(configJSON))},
						{Type: "file", Path: "tokenizer.json", Size: int64(len(tokenizerJSON))},
						{Type: "file", Path: "tokenizer_config.json", Size: int64(len(tokenizerConfigJSON))},
						{Type: "file", Path: "chat_template.jinja", Size: int64(len(chatTemplate))},
						{Type: "file", Path: "model.safetensors.index.json", Size: int64(len(indexJSON))},
						{
							Type: "file",
							Path: "model-00001-of-00001.safetensors",
							Size: 130,
							LFS:  &hfLFSMeta{OID: shardOID, Size: int64(len(shardBytes)), PointerSize: 130},
						},
						{Type: "file", Path: "extra/notes.txt", Size: 12},
					}
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(entries)
				case resolvePrefix + "config.json":
					_, _ = w.Write(configJSON)
				case resolvePrefix + "tokenizer.json":
					_, _ = w.Write(tokenizerJSON)
				case resolvePrefix + "tokenizer_config.json":
					_, _ = w.Write(tokenizerConfigJSON)
				case resolvePrefix + "chat_template.jinja":
					_, _ = w.Write(chatTemplate)
				case resolvePrefix + "model.safetensors.index.json":
					_, _ = w.Write(indexJSON)
				case resolvePrefix + "model-00001-of-00001.safetensors":
					http.Redirect(w, r, "http://"+net.JoinHostPort("cas-bridge.xethub.hf.co", cdnPort)+"/cas/shard-1", http.StatusFound)
				case resolvePrefix + "extra/notes.txt":
					ignoredRequested.Store(true)
					http.NotFound(w, r)
				default:
					http.NotFound(w, r)
				}
			}))
			defer hf.Close()

			hfAddr := strings.TrimPrefix(hf.URL, "http://")
			_, hfPort, err := net.SplitHostPort(hfAddr)
			if err != nil {
				t.Fatal(err)
			}
			setupHFDialRedirect(t, map[string]string{
				tc.host:                   hfAddr,
				"cas-bridge.xethub.hf.co": cdnAddr,
			})

			name := "http://" + net.JoinHostPort(tc.host, hfPort) + "/mlx-community/qwen3-mlx"
			if tc.tag != "" {
				name += ":" + tc.tag
			}

			var statuses []api.ProgressResponse
			if err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(resp api.ProgressResponse) {
				statuses = append(statuses, resp)
			}); err != nil {
				t.Fatalf("PullModel() error = %v", err)
			}

			if ignoredRequested.Load() {
				t.Fatal("unexpected download of unreferenced extra/notes.txt")
			}

			for i, auth := range hfAuthHeaders {
				if auth != "Bearer hf_test_secret" {
					t.Errorf("HF request %d Authorization = %q, want Bearer hf_test_secret", i, auth)
				}
			}
			if len(cdnAuthHeaders) == 0 {
				t.Fatal("expected CDN request for safetensors shard")
			}
			for i, auth := range cdnAuthHeaders {
				if auth != "" {
					t.Errorf("CDN request %d leaked Authorization header: %q", i, auth)
				}
			}

			var sawProgress, sawSuccess bool
			for _, st := range statuses {
				if st.Digest == "sha256:model" && st.Total > 0 && st.Completed > 0 {
					sawProgress = true
				}
				if st.Status == "success" {
					sawSuccess = true
				}
			}
			if !sawProgress {
				t.Fatalf("expected download progress with Digest sha256:model, got %+v", statuses)
			}
			if !sawSuccess {
				t.Fatalf("expected success progress status, got %+v", statuses)
			}

			parsed := model.ParseName(name)
			mf, err := manifest.ParseNamedManifest(parsed)
			if err != nil {
				t.Fatalf("ParseNamedManifest() error = %v", err)
			}
			if mf.Runner != manifest.RunnerMLX {
				t.Errorf("manifest.Runner = %q, want %q", mf.Runner, manifest.RunnerMLX)
			}
			if mf.Format != manifest.FormatSafetensors {
				t.Errorf("manifest.Format = %q, want %q", mf.Format, manifest.FormatSafetensors)
			}

			loaded, err := GetModel(name)
			if err != nil {
				t.Fatalf("GetModel() error = %v", err)
			}
			if !loaded.IsMLX() {
				t.Fatal("expected loaded model to report IsMLX() == true")
			}
			if loaded.Config.FileType != "int4" {
				t.Errorf("loaded.Config.FileType = %q, want int4", loaded.Config.FileType)
			}

			if len(*stagedDirs) != 1 {
				t.Fatalf("created staging dirs = %d, want 1", len(*stagedDirs))
			}
			if _, err := os.Stat((*stagedDirs)[0]); !os.IsNotExist(err) {
				t.Fatalf("staging directory %q was not cleaned up: %v", (*stagedDirs)[0], err)
			}
		})
	}
}

func TestPullModelHuggingFaceMLXRuntimeUnavailableFailsFast(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	setupHFTestHooks(t, fmt.Errorf("%w: no MLX library", mlxrunner.ErrRuntimeUnavailable), false)

	var weightsRequested atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/mlx-community/qwen3-mlx/manifests/latest":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
		case "/api/models/mlx-community/qwen3-mlx/tree/main":
			_ = json.NewEncoder(w).Encode([]hfTreeEntry{
				{Type: "file", Path: "config.json", Size: 64},
				{Type: "file", Path: "model.safetensors", Size: 1024},
			})
		default:
			weightsRequested.Store(true)
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, _ := net.SplitHostPort(srvAddr)
	setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/mlx-community/qwen3-mlx"
	err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if !errors.Is(err, mlxrunner.ErrRuntimeUnavailable) {
		t.Fatalf("PullModel() error = %v, want ErrRuntimeUnavailable", err)
	}
	if weightsRequested.Load() {
		t.Fatal("files were downloaded despite unavailable MLX runtime")
	}
}

func TestPullModelHuggingFaceUnsupportedArchFailsFast(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	setupHFTestHooks(t, nil, false)

	var weightsRequested atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/mlx-community/unknown-arch/manifests/latest":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
		case "/api/models/mlx-community/unknown-arch/tree/main":
			_ = json.NewEncoder(w).Encode([]hfTreeEntry{
				{Type: "file", Path: "config.json", Size: 64},
				{Type: "file", Path: "model.safetensors", Size: 1024},
			})
		case "/mlx-community/unknown-arch/resolve/main/config.json":
			_, _ = w.Write([]byte(`{"architectures":["UnsupportedForCausalLM"]}`))
		case "/mlx-community/unknown-arch/resolve/main/model.safetensors":
			weightsRequested.Store(true)
			http.Error(w, "should not download weights", http.StatusInternalServerError)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, _ := net.SplitHostPort(srvAddr)
	setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/mlx-community/unknown-arch"
	err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if !errors.Is(err, create.ErrUnsupportedMLXArchitecture) {
		t.Fatalf("PullModel() error = %v, want ErrUnsupportedMLXArchitecture", err)
	}
	if weightsRequested.Load() {
		t.Fatal("model.safetensors was downloaded despite unsupported architecture")
	}
}

func TestPullModelHuggingFaceIncompatibleRunnerRejected(t *testing.T) {
	for _, runner := range []string{manifest.RunnerLlamaCPP, manifest.RunnerGGML} {
		t.Run(runner, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())

			var hubCalled atomic.Bool
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v2/mlx-community/qwen3-mlx/manifests/latest" {
					w.WriteHeader(http.StatusBadRequest)
					_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
					return
				}
				hubCalled.Store(true)
				http.NotFound(w, r)
			}))
			defer ts.Close()

			srvAddr := strings.TrimPrefix(ts.URL, "http://")
			_, port, _ := net.SplitHostPort(srvAddr)
			setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

			name := "http://" + net.JoinHostPort("hf.co", port) + "/mlx-community/qwen3-mlx"
			err := PullModel(t.Context(), name, runner, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
			if !errors.Is(err, manifest.ErrNoCompatibleManifest) {
				t.Fatalf("PullModel(runner=%q) error = %v, want ErrNoCompatibleManifest", runner, err)
			}
			if hubCalled.Load() {
				t.Fatal("HF Hub API was called despite incompatible runner")
			}
		})
	}
}

func TestPullModelHuggingFaceNonSafetensorsRepoError(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	setupHFTestHooks(t, nil, false)

	var resolveCalled atomic.Bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/org/pytorch-only/manifests/latest":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
		case "/api/models/org/pytorch-only/tree/main":
			_ = json.NewEncoder(w).Encode([]hfTreeEntry{
				{Type: "file", Path: "README.md", Size: 100},
				{Type: "file", Path: "pytorch_model.bin", Size: 4096},
			})
		default:
			resolveCalled.Store(true)
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, _ := net.SplitHostPort(srvAddr)
	setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/org/pytorch-only"
	err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil {
		t.Fatal("expected error for non-GGUF non-safetensors repository, got nil")
	}
	if !strings.Contains(err.Error(), "not GGUF") || !strings.Contains(err.Error(), "safetensors") {
		t.Fatalf("unexpected error message: %v", err)
	}
	if resolveCalled.Load() {
		t.Fatal("resolve endpoint was called for invalid repository")
	}
}

func TestPullModelHuggingFaceCleansUpTempDirOnFailure(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	stagedDirs := setupHFTestHooks(t, nil, true)

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/mlx-community/broken-download/manifests/latest":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
		case "/api/models/mlx-community/broken-download/tree/main":
			_ = json.NewEncoder(w).Encode([]hfTreeEntry{
				{Type: "file", Path: "config.json", Size: 64},
				{Type: "file", Path: "model.safetensors", Size: 1024},
			})
		case "/mlx-community/broken-download/resolve/main/config.json":
			_, _ = w.Write([]byte(`{"architectures":["Qwen3ForCausalLM"]}`))
		case "/mlx-community/broken-download/resolve/main/model.safetensors":
			http.Error(w, "upstream failure", http.StatusBadGateway)
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, _ := net.SplitHostPort(srvAddr)
	setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/mlx-community/broken-download"
	err := PullModel(t.Context(), name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil {
		t.Fatal("expected error on weight download failure, got nil")
	}
	if len(*stagedDirs) != 1 {
		t.Fatalf("expected 1 staging dir created, got %d", len(*stagedDirs))
	}
	if _, statErr := os.Stat((*stagedDirs)[0]); !os.IsNotExist(statErr) {
		t.Fatalf("staging directory %q still exists after failed pull: %v", (*stagedDirs)[0], statErr)
	}
}

func TestHFHTTPClientRedirectPolicyAndAuthStripping(t *testing.T) {
	t.Run("strips authorization on CDN redirect and preserves on HF host", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			target   string
			allowed  bool
			wantAuth string
		}{
			{name: "hf to xethub cdn", target: "cas-bridge.xethub.hf.co", allowed: true, wantAuth: ""},
			{name: "hf to huggingface", target: "huggingface.co", allowed: true, wantAuth: "Bearer secret-tok"},
			{name: "hf to external ip", target: "93.184.216.34", allowed: false},
			{name: "hf to private ip", target: "127.0.0.1", allowed: false},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var hit atomic.Bool
				var gotAuth string
				targetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					hit.Store(true)
					gotAuth = r.Header.Get("Authorization")
					_, _ = w.Write([]byte("ok"))
				}))
				defer targetSrv.Close()

				targetAddr := strings.TrimPrefix(targetSrv.URL, "http://")
				_, targetPort, err := net.SplitHostPort(targetAddr)
				if err != nil {
					t.Fatal(err)
				}

				originSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					http.Redirect(w, r, "http://"+net.JoinHostPort(tc.target, targetPort)+"/blob", http.StatusFound)
				}))
				defer originSrv.Close()

				originAddr := strings.TrimPrefix(originSrv.URL, "http://")
				_, originPort, err := net.SplitHostPort(originAddr)
				if err != nil {
					t.Fatal(err)
				}

				setupHFDialRedirect(t, map[string]string{
					"hf.co":   originAddr,
					tc.target: targetAddr,
				})

				baseURL := &url.URL{Scheme: "http", Host: net.JoinHostPort("hf.co", originPort)}
				client := newHFHTTPClient(baseURL, &registryOptions{Insecure: false}, "secret-tok")
				reqURL := &url.URL{Scheme: "http", Host: baseURL.Host, Path: "/org/repo/resolve/main/model.safetensors"}
				req, err := newHFRequest(t.Context(), reqURL, "secret-tok")
				if err != nil {
					t.Fatal(err)
				}

				resp, err := client.Do(req)
				if resp != nil && resp.Body != nil {
					resp.Body.Close()
				}
				if tc.allowed {
					if err != nil {
						t.Fatalf("client.Do() error = %v, want nil", err)
					}
					if !hit.Load() {
						t.Fatal("target server was not reached")
					}
					if gotAuth != tc.wantAuth {
						t.Fatalf("target Authorization = %q, want %q", gotAuth, tc.wantAuth)
					}
					return
				}
				if !errors.Is(err, errBlockedRedirect) {
					t.Fatalf("client.Do() error = %v, want errBlockedRedirect", err)
				}
				if hit.Load() {
					t.Fatal("blocked redirect target was contacted")
				}
			})
		}
	})

	t.Run("rejects https to http downgrade", func(t *testing.T) {
		baseURL := &url.URL{Scheme: "https", Host: "hf.co"}
		client := newHFHTTPClient(baseURL, &registryOptions{Insecure: true}, "secret-tok")
		viaReq, _ := http.NewRequest(http.MethodGet, "https://hf.co/org/repo/resolve/main/config.json", nil)
		nextReq, _ := http.NewRequest(http.MethodGet, "http://hf.co/org/repo/resolve/main/config.json", nil)
		err := client.CheckRedirect(nextReq, []*http.Request{viaReq})
		if err == nil || !strings.Contains(err.Error(), "https registry redirecting to http") {
			t.Fatalf("CheckRedirect() error = %v, want https->http downgrade rejection", err)
		}
	})
}

func TestDownloadHFFileDigestMismatch(t *testing.T) {
	stageDir := t.TempDir()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("corrupted-weights"))
	}))
	defer ts.Close()

	u, err := url.Parse(ts.URL + "/file.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	entry := hfTreeEntry{
		Type: "file",
		Path: "model.safetensors",
		Size: 17,
		LFS: &hfLFSMeta{
			OID:  strings.Repeat("a", 64),
			Size: 17,
		},
	}
	err = downloadHFFile(t.Context(), ts.Client(), u, "", stageDir, "model.safetensors", entry, newHFProgressTracker(17, nil))
	if !errors.Is(err, errDigestMismatch) {
		t.Fatalf("downloadHFFile() error = %v, want errDigestMismatch", err)
	}
}

func TestPullModelHuggingFaceContextCanceledCleansUpTempDir(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	stagedDirs := setupHFTestHooks(t, nil, true)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/mlx-community/cancel-download/manifests/latest":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Repository is not GGUF or is not compatible with llama.cpp"}`))
		case "/api/models/mlx-community/cancel-download/tree/main":
			_ = json.NewEncoder(w).Encode([]hfTreeEntry{
				{Type: "file", Path: "config.json", Size: 64},
				{Type: "file", Path: "model.safetensors", Size: 1024},
			})
		case "/mlx-community/cancel-download/resolve/main/config.json":
			_, _ = w.Write([]byte(`{"architectures":["Qwen3ForCausalLM"]}`))
		case "/mlx-community/cancel-download/resolve/main/model.safetensors":
			cancel()
			_, _ = w.Write([]byte("partial"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	srvAddr := strings.TrimPrefix(ts.URL, "http://")
	_, port, _ := net.SplitHostPort(srvAddr)
	setupHFDialRedirect(t, map[string]string{"hf.co": srvAddr})

	name := "http://" + net.JoinHostPort("hf.co", port) + "/mlx-community/cancel-download"
	err := PullModel(ctx, name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("PullModel() error = %v, want context.Canceled", err)
	}
	if len(*stagedDirs) != 1 {
		t.Fatalf("expected 1 staging dir created, got %d", len(*stagedDirs))
	}
	if _, statErr := os.Stat((*stagedDirs)[0]); !os.IsNotExist(statErr) {
		t.Fatalf("staging directory %q still exists after canceled pull: %v", (*stagedDirs)[0], statErr)
	}
}
