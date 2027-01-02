//go:build windows || darwin

package main

import (
	"context"
	"log/slog"
	"sync"

	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/store"
)

// supervised is the Ollama server the app runs for as long as it does.
type supervised struct {
	ctx    context.Context
	server *server.Server
	done   chan error

	mu     sync.Mutex
	cancel context.CancelFunc
}

func startOllama(ctx context.Context, st *store.Store, dev bool) *supervised {
	s := &supervised{ctx: ctx, server: server.New(st, dev), done: make(chan error, 1)}
	slog.Info("starting ollama server")
	s.run()
	return s
}

func (s *supervised) run() {
	ctx, cancel := context.WithCancel(s.ctx)
	s.cancel = cancel
	go func() {
		s.done <- s.server.Run(ctx)
	}()
}

// Restart starts the server again, with the settings it reads as it starts.
func (s *supervised) Restart() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cancel()
	<-s.done
	s.run()
}

// Stop stops the server and waits for it.
func (s *supervised) Stop() {
	s.cancel()
	<-s.done
}

// Status is nil: the app always runs this server, so its settings apply.
func (s *supervised) Status() func(context.Context) (string, bool) { return nil }
