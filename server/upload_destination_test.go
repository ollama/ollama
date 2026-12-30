package server

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestUploadBlobUsesDestination(t *testing.T) {
	for _, tc := range []struct {
		name         string
		sameRegistry bool
	}{
		{name: "different registries"},
		{name: "different repositories", sameRegistry: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testUploadBlobUsesDestination(t, tc.sameRegistry)
		})
	}
}

func testUploadBlobUsesDestination(t *testing.T, sameRegistry bool) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer, err := manifest.NewLayer(strings.NewReader("shared layer"), manifest.MediaTypeImageModel)
	if err != nil {
		t.Fatal(err)
	}

	secondHandler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			http.Error(w, "second repository rejected upload", http.StatusBadRequest)
		default:
			t.Errorf("unexpected second repository request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
		}
	})
	firstStarted := make(chan struct{})
	firstRegistry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v2/test/other-model/") {
			secondHandler.ServeHTTP(w, r)
			return
		}
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			w.Header().Set("Location", "http://"+r.Host+"/upload")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			_, _ = io.Copy(io.Discard, r.Body)
			close(firstStarted)
			<-r.Context().Done()
		default:
			t.Errorf("unexpected first registry request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer firstRegistry.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	firstErr := make(chan error, 1)
	go func() {
		name := model.ParseName(firstRegistry.URL + "/test/model")
		firstErr <- uploadBlob(ctx, name, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}()
	defer func() {
		cancel()
		if err := <-firstErr; !errors.Is(err, context.Canceled) {
			t.Errorf("first upload returned %v, want cancellation", err)
		}
	}()

	select {
	case <-firstStarted:
	case <-ctx.Done():
		t.Fatal("first registry did not receive its blob")
	}

	secondModel := firstRegistry.URL + "/test/other-model"
	if !sameRegistry {
		secondRegistry := httptest.NewServer(secondHandler)
		defer secondRegistry.Close()
		secondModel = secondRegistry.URL + "/test/model"
	}
	secondCtx, cancelSecond := context.WithTimeout(ctx, time.Second)
	defer cancelSecond()
	name := model.ParseName(secondModel)
	err = uploadBlob(secondCtx, name, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil || !strings.Contains(err.Error(), "second repository rejected upload") {
		t.Fatalf("second upload returned %v, want its repository's error", err)
	}
}
