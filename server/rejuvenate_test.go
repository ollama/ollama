//go:build linux

package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestRejuvenateHandlerTier15(t *testing.T) {
	gin.SetMode(gin.TestMode)
	lastRejuvenateUnixNano.Store(0)
	s := &Server{}
	r := gin.New()
	r.POST("/api/rejuvenate", s.RejuvenateHandler)

	req := httptest.NewRequest(http.MethodPost, "/api/rejuvenate", nil)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	var resp map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp))
	require.Equal(t, "rejuvenated", resp["status"])
	require.Equal(t, "1.5", resp["tier"])
}

func TestRejuvenateHandlerCooldown(t *testing.T) {
	gin.SetMode(gin.TestMode)
	lastRejuvenateUnixNano.Store(0)
	s := &Server{}
	r := gin.New()
	r.POST("/api/rejuvenate", s.RejuvenateHandler)

	// First call succeeds.
	w1 := httptest.NewRecorder()
	r.ServeHTTP(w1, httptest.NewRequest(http.MethodPost, "/api/rejuvenate", nil))
	require.Equal(t, http.StatusOK, w1.Code)

	// Immediate second call within cooldown must return 429 Too Many Requests.
	w2 := httptest.NewRecorder()
	r.ServeHTTP(w2, httptest.NewRequest(http.MethodPost, "/api/rejuvenate", nil))
	require.Equal(t, http.StatusTooManyRequests, w2.Code)
}
