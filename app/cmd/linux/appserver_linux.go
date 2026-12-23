//go:build linux

package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	appserver "github.com/ollama/ollama/app/server"
	appstore "github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/envconfig"
)

// appServer supervises an Ollama server child process, matching the macOS and
// Windows app model.
type appServer struct {
	srv *appserver.Server

	mu      sync.Mutex
	cancel  context.CancelFunc
	done    chan struct{}
	running bool
	serving bool
	closed  bool
}

// errAppServerClosed is returned when a start is attempted after the app began
// shutting down. It prevents a queued settings restart from spawning a child
// that would outlive the app.
var errAppServerClosed = errors.New("the app is shutting down")

func newAppServer(st *appstore.Store, dev bool) *appServer {
	a := &appServer{srv: appserver.New(st, dev)}
	a.srv.OnChild = a.setServing
	return a
}

func (a *appServer) setServing(serving bool) {
	a.mu.Lock()
	a.serving = serving
	a.mu.Unlock()
}

// Serving reports whether a child process is currently alive. It differs from
// Running, which stays true while the supervisor retries between children.
func (a *appServer) Serving() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.running && a.serving
}

func (a *appServer) Start(ctx context.Context) error {
	a.mu.Lock()
	if a.running {
		a.mu.Unlock()
		return nil
	}
	if a.closed {
		a.mu.Unlock()
		return errAppServerClosed
	}
	runCtx, cancel := context.WithCancel(context.Background())
	a.cancel = cancel
	a.done = make(chan struct{})
	a.running = true
	done := a.done
	a.mu.Unlock()

	go func() {
		defer close(done)
		if err := a.srv.Run(runCtx); err != nil && !errors.Is(err, context.Canceled) {
			slog.Warn("ollama server", "error", err)
		}
		a.mu.Lock()
		a.running = false
		a.cancel = nil
		a.mu.Unlock()
	}()

	return a.waitForServer(ctx)
}

func (a *appServer) Stop(ctx context.Context) error {
	a.mu.Lock()
	cancel := a.cancel
	done := a.done
	a.mu.Unlock()
	if cancel == nil {
		return nil
	}
	cancel()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (a *appServer) Restart(ctx context.Context) error {
	if err := a.Stop(ctx); err != nil {
		return err
	}
	return a.Start(ctx)
}

// Close stops the child for the last time and rejects any later start.
func (a *appServer) Close(ctx context.Context) error {
	a.mu.Lock()
	a.closed = true
	a.mu.Unlock()
	return a.Stop(ctx)
}

func (a *appServer) Running() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.running
}

func (a *appServer) waitForServer(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	client := api.NewClient(envconfig.ConnectableHost(), http.DefaultClient)
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()
	for {
		if !a.Running() {
			return errors.New("ollama server exited during startup")
		}
		if err := client.Heartbeat(ctx); err == nil {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}
