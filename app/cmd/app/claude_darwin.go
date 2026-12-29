package main

import (
	"log/slog"
	"net/http"
	"net/http/httputil"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/cmd/launch"
	"github.com/ollama/ollama/envconfig"
)

// serveClaude moves Claude Desktop to Ollama's server from the gateway that earlier
// versions of the app ran. A Claude that's open asks the gateway until it's reopened, so
// that's passed on.
func serveClaude() {
	claude := &launch.ClaudeDesktop{}
	if !claude.UsesOllamaGateway() {
		return
	}
	var headers atomic.Pointer[map[string]string]
	go func() {
		for claude.UsesOllamaGateway() {
			h, err := claude.MoveToServer()
			headers.Store(&h)
			if err == nil {
				return
			}
			slog.Warn("failed to move Claude Desktop to the server", "error", err)
			time.Sleep(time.Minute)
		}
	}()
	err := http.ListenAndServe(launch.ClaudeDesktopAppAddr, passClaudeOn(&headers))
	slog.Warn("failed to pass Claude Desktop on to the server", "error", err)
}

// passClaudeOn passes requests on to Ollama's server, with the headers that Claude sends
// once it's reopened.
func passClaudeOn(headers *atomic.Pointer[map[string]string]) http.Handler {
	server := httputil.NewSingleHostReverseProxy(envconfig.ConnectableHost())
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if h := headers.Load(); h != nil {
			for name, value := range *h {
				r.Header.Set(name, value)
			}
		}
		server.ServeHTTP(w, r)
	})
}
