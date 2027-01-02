//go:build windows || darwin || linux

package ui

import (
	"fmt"
	"net/http"
	"runtime"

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

type asApp struct{}

func (asApp) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("User-Agent", fmt.Sprintf("ollama/%[1]s (%[2]s %[3]s) app/%[1]s Go/%[4]s", version.Version, runtime.GOARCH, runtime.GOOS, runtime.Version()))
	return http.DefaultTransport.RoundTrip(r)
}
