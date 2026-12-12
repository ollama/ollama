package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// Exercise the actual streaming route and disk writes; all registry and blob
// bytes come from the local HTTP fixture, even though the model names hf.co.
func TestHFManifestPullLifecycle(t *testing.T) {
	for _, scenario := range []string{"short_cooldown", "auth_then_cooldown", "blob_head_429"} {
		t.Run(scenario, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			if scenario == "auth_then_cooldown" {
				home := t.TempDir()
				t.Setenv("HOME", home)
				t.Setenv("USERPROFILE", home)
				writeTestOllamaPrivateKey(t, home)
			}
			const name = "hf.co/owner/item:latest"
			const manifestPath = "/v2/owner/item/manifests/latest"
			layerData := []byte("synthetic model layer for the pull transport")
			layerDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(layerData))
			blobPath := "/v2/owner/item/blobs/" + layerDigest
			configData := []byte(`{"architecture":"test"}`)
			configDigest := fmt.Sprintf("sha256:%x", sha256.Sum256(configData))
			configPath, err := manifest.BlobsPath(configDigest)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(configPath, configData, 0o600); err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(manifest.Manifest{
				SchemaVersion: 2,
				MediaType:     manifest.MediaTypeManifest,
				Config:        manifest.Layer{MediaType: "application/vnd.docker.container.image.v1+json", Digest: configDigest, Size: int64(len(configData))},
				Layers:        []manifest.Layer{{MediaType: "application/vnd.ollama.image.model", Digest: layerDigest, Size: int64(len(layerData))}},
			})
			if err != nil {
				t.Fatal(err)
			}

			var manifests, tokens, heads, discoveries, chunks atomic.Int32
			manifestTimes := make(chan time.Time, 5)
			reg := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case manifestPath:
					attempt := manifests.Add(1)
					select {
					case manifestTimes <- time.Now():
					default:
						t.Error("too many manifest requests")
					}
					limitedAttempt := int32(1)
					if scenario == "auth_then_cooldown" {
						if attempt == 1 {
							w.Header().Set("WWW-Authenticate", `Bearer realm="http://hf.co/token"`)
							w.WriteHeader(http.StatusUnauthorized)
							return
						}
						if r.Header.Get("Authorization") != "Bearer one-test-token" {
							t.Error("manifest retry lost token from 401 challenge")
						}
						limitedAttempt = 2
					}
					if scenario != "blob_head_429" && attempt == limitedAttempt {
						w.Header().Set("Retry-After", "1")
						http.Error(w, "HF_TOKEN is not used by this fixture", http.StatusTooManyRequests)
						return
					}
					w.Header().Set("Content-Type", manifest.MediaTypeManifest)
					w.Write(data)
				case "/token":
					tokens.Add(1)
					w.Write([]byte(`{"token":"one-test-token"}`))
				case blobPath:
					if r.Method == http.MethodHead {
						heads.Add(1)
						if scenario == "blob_head_429" {
							w.Header().Set("Retry-After", "1")
							w.WriteHeader(http.StatusTooManyRequests)
							return
						}
						w.Header().Set("Content-Length", strconv.Itoa(len(layerData)))
						return
					}
					discoveries.Add(1)
					addr := r.Context().Value(http.LocalAddrContextKey).(net.Addr)
					w.Header().Set("Location", "http://"+addr.String()+"/content")
					w.WriteHeader(http.StatusTemporaryRedirect)
				case "/content":
					chunks.Add(1)
					http.ServeContent(w, r, "layer", time.Time{}, bytes.NewReader(layerData))
				default:
					t.Errorf("unexpected registry request %s %s", r.Method, r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer reg.Close()
			useHFPullTestRegistry(t, reg)

			router := gin.New()
			router.POST("/api/pull", new(Server).PullHandler)
			rec := runHFTestPull(t.Context(), router)
			body := rec.Body.String()
			if rec.Code != http.StatusOK || !strings.Contains(body, `"status":"pulling manifest"`) {
				t.Fatalf("unexpected pull protocol: %d %s", rec.Code, body)
			}
			if scenario == "blob_head_429" {
				if !strings.Contains(body, `"error":"429:`) || strings.Contains(body, "Hugging Face rate limited the manifest") || strings.Contains(body, `"status":"success"`) {
					t.Errorf("unexpected blob 429 stream: %s", body)
				}
				if manifests.Load() != 1 || heads.Load() != 1 || discoveries.Load() != 0 || chunks.Load() != 0 {
					t.Errorf("blob 429 changed request sequence: manifests=%d HEADs=%d discoveries=%d chunks=%d", manifests.Load(), heads.Load(), discoveries.Load(), chunks.Load())
				}
				if _, err := manifest.ParseNamedManifest(model.ParseName(name)); !os.IsNotExist(err) {
					t.Errorf("failed blob pull wrote a manifest: %v", err)
				}
				return
			}

			wantManifests, wantTokens := int32(2), int32(0)
			if scenario == "auth_then_cooldown" {
				wantManifests, wantTokens = 3, 1
			}
			if manifests.Load() != wantManifests || tokens.Load() != wantTokens || heads.Load() != 1 || discoveries.Load() != 1 || chunks.Load() != 1 {
				t.Fatalf("unexpected request sequence: manifests=%d tokens=%d HEADs=%d discoveries=%d chunks=%d; stream=%s", manifests.Load(), tokens.Load(), heads.Load(), discoveries.Load(), chunks.Load(), body)
			}
			if wantTokens != 0 {
				<-manifestTimes // the first request was challenged, not throttled
			}
			throttled, retried := <-manifestTimes, <-manifestTimes
			if retried.Sub(throttled) < time.Second {
				t.Errorf("retried before the registry cooldown: %s", retried.Sub(throttled))
			}
			if !strings.Contains(body, `"status":"verifying sha256 digest"`) || !strings.Contains(body, `"status":"success"`) || strings.Contains(body, `"error":`) {
				t.Errorf("expected successful streaming pull: %s", body)
			}
			stored, err := manifest.ParseNamedManifest(model.ParseName(name))
			if err != nil || len(stored.Layers) != 1 || stored.Layers[0].Digest != layerDigest {
				t.Fatalf("unexpected stored manifest: %v, %v", stored, err)
			}
			localBlob, err := manifest.BlobsPath(layerDigest)
			if err != nil {
				t.Fatal(err)
			}
			if got, err := os.ReadFile(localBlob); err != nil || !bytes.Equal(got, layerData) {
				t.Errorf("wrong stored blob: %q, %v", got, err)
			}
		})
	}
}

func TestHFManifestPullLifecycleCancel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var manifests atomic.Int32
	sent429 := make(chan struct{}, 1)
	reg := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v2/owner/item/manifests/latest" {
			t.Errorf("unexpected request %s", r.URL.Path)
		}
		manifests.Add(1)
		w.Header().Set("Retry-After", "5")
		w.WriteHeader(http.StatusTooManyRequests)
		w.(http.Flusher).Flush()
		select {
		case sent429 <- struct{}{}:
		default:
		}
	}))
	defer reg.Close()
	useHFPullTestRegistry(t, reg)
	router := gin.New()
	router.POST("/api/pull", new(Server).PullHandler)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	finished := make(chan *responseRecorder, 1)
	go func() { finished <- runHFTestPull(ctx, router) }()
	select {
	case <-sent429:
	case <-ctx.Done():
		t.Fatal("fixture never returned 429")
	}
	select {
	case rec := <-finished:
		t.Fatalf("pull ended before cancellation: %s", rec.Body.String())
	case <-time.After(100 * time.Millisecond):
	}
	cancel()
	select {
	case rec := <-finished:
		if got := rec.Body.String(); !strings.Contains(got, "context canceled") || strings.Contains(got, `"status":"success"`) {
			t.Errorf("unexpected canceled pull stream: %s", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("route did not honor cancellation during retry cooldown")
	}
	if got := manifests.Load(); got != 1 {
		t.Errorf("manifest requests = %d, want exactly one", got)
	}
}

func useHFPullTestRegistry(t *testing.T, reg *httptest.Server) {
	t.Helper()
	old := testMakeRequestDialContext
	testMakeRequestDialContext = func(ctx context.Context, network, _ string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, reg.Listener.Addr().String())
	}
	t.Cleanup(func() { testMakeRequestDialContext = old })
}

func runHFTestPull(ctx context.Context, router http.Handler) *responseRecorder {
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/pull", strings.NewReader(`{"model":"hf.co/owner/item:latest","insecure":true}`))
	req.Header.Set("Content-Type", "application/json")
	rec := NewRecorder()
	router.ServeHTTP(rec, req)
	return rec
}
