//go:build windows || darwin

package ui

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"runtime"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/envconfig"
)

// web says it's the app that asks, and its version, which Ollama passes on with
// what's for the cloud.
var web = &http.Client{Transport: asApp{}}

// NewClient returns a client for the Ollama on this computer.
func NewClient() *api.Client {
	return api.NewClient(envconfig.Host(), web)
}

// steady is Ollama, which doesn't start again for a setting while it answers.
// What's asked once a setting has changed waits for it to.
type steady struct {
	*api.Client
	answering *semaphore.Weighted
}

const everything = math.MaxInt64

func (c steady) Chat(ctx context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	if err := c.answering.Acquire(ctx, 1); err != nil {
		return err
	}
	defer c.answering.Release(1)
	return c.Client.Chat(ctx, req, fn)
}

type asApp struct{}

func (asApp) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("User-Agent", fmt.Sprintf("ollama/%[1]s (%[2]s %[3]s) app/%[1]s Go/%[4]s", version.Version, runtime.GOARCH, runtime.GOOS, runtime.Version()))
	return http.DefaultTransport.RoundTrip(r)
}
