package server

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestAnthropicBrowserPreflight(t *testing.T) {
	gin.SetMode(gin.TestMode)
	h, err := (&Server{}).GenerateRoutes()
	require.NoError(t, err)

	const origin = "http://localhost:3000"
	req := httptest.NewRequest(http.MethodOptions, "/v1/messages", nil)
	req.Host = "localhost:11434"
	req.Header.Set("Origin", origin)
	req.Header.Set("Access-Control-Request-Method", http.MethodPost)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)

	require.Equal(t, http.StatusNoContent, w.Code)
	require.Equal(t, origin, w.Header().Get("Access-Control-Allow-Origin"))
	require.Contains(t, w.Header().Get("Access-Control-Allow-Methods"), http.MethodPost)

	// The server lists the headers it allows and the browser blocks the
	// request if any header it needs to send is missing from that list.
	allowed := make(map[string]bool)
	for name := range strings.SplitSeq(w.Header().Get("Access-Control-Allow-Headers"), ",") {
		allowed[strings.ToLower(strings.TrimSpace(name))] = true
	}

	for _, name := range []string{
		"content-type",
		"x-api-key",
		"anthropic-version",
		"anthropic-beta",
		"anthropic-dangerous-direct-browser-access",
		"x-stainless-helper",
		"x-stainless-helper-method",
		"x-stainless-retry-count",
		"x-stainless-timeout",
	} {
		t.Run(name, func(t *testing.T) {
			if !allowed[name] {
				t.Errorf("preflight does not allow %q", name)
			}
		})
	}
}
