//go:build harmonyos

package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

func TestHarmonyCoreActivePullTracking(t *testing.T) {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	registerHarmonyPullRoutes(r)

	harmonyCorePulls.mu.Lock()
	harmonyCorePulls.tasks = make(map[string]*harmonyCoreDownload)
	harmonyCorePulls.active = make(map[string]int)
	harmonyCorePulls.mu.Unlock()

	var forwarded []api.ProgressResponse
	wrapped, finish := harmonyTrackPull("qwen3.5:9b", func(resp api.ProgressResponse) {
		forwarded = append(forwarded, resp)
	})
	wrapped(api.ProgressResponse{Status: "pulling sha256:abc", Digest: "sha256:abc", Total: 2000, Completed: 750})
	if len(forwarded) != 1 || forwarded[0].Completed != 750 {
		t.Fatalf("expected progress callback forwarded, got %+v", forwarded)
	}

	// Active pull is visible via GET /api/harmony/active-pulls.
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/harmony/active-pulls", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET active-pulls status=%d", rec.Code)
	}
	var listed struct {
		Downloads []harmonyCoreDownload `json:"downloads"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listed); err != nil {
		t.Fatalf("decode active-pulls: %v", err)
	}
	if len(listed.Downloads) != 1 || listed.Downloads[0].Model != "qwen3.5:9b" || listed.Downloads[0].Status != "downloading" {
		t.Fatalf("unexpected active pulls: %+v", listed.Downloads)
	}
	if p := listed.Downloads[0].Digests["sha256:abc"]; p.Total != 2000 || p.Completed != 750 {
		t.Fatalf("unexpected progress: %+v", p)
	}

	// Active pull cannot be forgotten while running.
	delActive := httptest.NewRecorder()
	r.ServeHTTP(delActive, httptest.NewRequest(http.MethodDelete, "/api/harmony/active-pulls", strings.NewReader(`{"model":"qwen3.5:9b"}`)))
	if delActive.Code != http.StatusConflict {
		t.Fatalf("expected 409 for active pull delete, got %d", delActive.Code)
	}

	// Cancelled pull becomes paused and can be forgotten.
	finish(context.Canceled)
	snap := harmonyCorePulls.snapshot()
	if len(snap) != 1 || snap[0].Status != "paused" {
		t.Fatalf("expected paused after cancel, got %+v", snap)
	}
	delPaused := httptest.NewRecorder()
	r.ServeHTTP(delPaused, httptest.NewRequest(http.MethodDelete, "/api/harmony/active-pulls", strings.NewReader(`{"model":"qwen3.5:9b"}`)))
	if delPaused.Code != http.StatusNoContent {
		t.Fatalf("expected 204 for paused pull delete, got %d", delPaused.Code)
	}

	// Completed pull is removed automatically.
	_, finishOK := harmonyTrackPull("qwen3.5:9b", nil)
	finishOK(nil)
	if len(harmonyCorePulls.snapshot()) != 0 {
		t.Fatalf("expected completed pull cleared, got %+v", harmonyCorePulls.snapshot())
	}
}
