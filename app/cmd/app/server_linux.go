//go:build linux

package main

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/internal/service"
)

// On Linux an Ollama server is often there already, as a systemd service.
// The app runs one of its own only when nothing else does, and otherwise
// works with the one it finds (service.Mode).
type linuxServer struct {
	store *store.Store
	mgr   *service.Manager
	child *appServer

	applies sync.WaitGroup
	// applying has one change applied at a time, each with the latest
	// settings.
	applying sync.Mutex
}

// ollamaServer is the one running, for the tray.
var ollamaServer *linuxServer

func startOllama(_ context.Context, st *store.Store, dev bool) *linuxServer {
	s := &linuxServer{store: st, mgr: service.NewManager(""), child: newAppServer(st, dev)}
	s.mgr.SetAppServer(s.child)
	ollamaServer = s
	syncSettings(st, s.mgr)
	s.applies.Add(1)
	go func() {
		defer s.applies.Done()
		mode, readOnly := s.mgr.SettingsState(context.Background())
		if mode != service.ModeApp || readOnly {
			slog.Info("using the ollama server that's there", "mode", mode)
			return
		}
		slog.Info("starting ollama server")
		if err := s.child.Start(context.Background()); err != nil {
			slog.Warn("could not start app-managed server", "error", err)
		}
	}()
	return s
}

// Restart applies the settings to whichever server the app manages. It
// doesn't wait, as a systemd service can take a while.
func (s *linuxServer) Restart() {
	s.applies.Add(1)
	go func() {
		defer s.applies.Done()
		s.applying.Lock()
		defer s.applying.Unlock()
		applySettings(s.store, s.mgr)
	}()
}

// Stop stops the app's own server. A systemd service keeps running.
func (s *linuxServer) Stop() {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	done := make(chan struct{})
	go func() {
		s.applies.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-ctx.Done():
	}
	if err := s.child.Close(ctx); err != nil {
		slog.Warn("could not stop the ollama server", "error", err)
	}
}

// Status says who runs the server, and whether the app can't change how.
func (s *linuxServer) Status() func(context.Context) (string, bool) {
	return func(ctx context.Context) (string, bool) {
		mode, readOnly := s.mgr.SettingsState(ctx)
		return string(mode), readOnly
	}
}

// installService has a systemd user service take over from the app's server.
func (s *linuxServer) installService(ctx context.Context) error {
	settings, err := s.store.Settings()
	if err != nil {
		return err
	}
	cloudDisabled, err := s.store.CloudDisabled()
	if err != nil {
		return err
	}
	return s.mgr.InstallUserService(ctx, serviceSettings(settings, cloudDisabled))
}

func serviceSettings(settings store.Settings, cloudDisabled bool) service.Settings {
	return service.Settings{
		Expose:        settings.Expose,
		Browser:       settings.Browser,
		Models:        settings.Models,
		ContextLength: settings.ContextLength,
		CloudDisabled: cloudDisabled,
	}
}

func applySettings(st *store.Store, mgr *service.Manager) {
	settings, err := st.Settings()
	if err != nil {
		slog.Warn("could not read settings", "error", err)
		return
	}
	cloudDisabled, err := st.CloudDisabled()
	if err != nil {
		slog.Warn("could not read cloud setting", "error", err)
		return
	}

	err = mgr.ApplySettings(context.Background(), serviceSettings(settings, cloudDisabled))
	switch {
	case errors.Is(err, service.ErrSystemManaged):
		slog.Warn("settings saved, but Ollama is managed by the system service", "hint", "sudo systemctl restart ollama")
	case errors.Is(err, service.ErrUnmanaged):
		slog.Warn("settings saved, but no Ollama user service is available")
	case err != nil:
		slog.Warn("could not apply settings", "error", err)
	default:
		slog.Info("applied settings")
	}
}

func syncSettings(st *store.Store, mgr *service.Manager) {
	env, mode := mgr.ServiceEnvironment(context.Background())
	if env == nil {
		return
	}
	settings, err := st.Settings()
	if err != nil {
		slog.Warn("could not read settings for sync", "error", err)
		return
	}
	cloudDisabled, _, err := st.CloudStatus()
	if err != nil {
		// Keep syncing the other settings; just do not reconcile cloud.
		slog.Warn("could not read cloud setting for sync", "error", err)
		delete(env, "OLLAMA_NO_CLOUD")
	}

	settings, disableCloud, changed := mergeServiceEnvironment(settings, cloudDisabled, env)
	if disableCloud != nil {
		if err := st.SetCloudEnabled(!*disableCloud); err != nil {
			slog.Warn("could not save synced cloud setting", "error", err)
		} else {
			changed = true
		}
	}
	if !changed {
		return
	}
	if err := st.SetSettings(settings); err != nil {
		slog.Warn("could not save synced settings", "error", err)
		return
	}
	slog.Info("synced settings from the Ollama service", "mode", mode)
}

// mergeServiceEnvironment applies a service environment to the desktop
// settings. disableCloud is nil when the service has no opinion: an
// OLLAMA_NO_CLOUD=0 value must not clear the user's independent opt-out stored
// in ~/.ollama/server.json.
func mergeServiceEnvironment(settings store.Settings, cloudDisabled bool, env map[string]string) (store.Settings, *bool, bool) {
	changed := false
	if v := env["OLLAMA_MODELS"]; v != "" && v != settings.Models {
		settings.Models = v
		changed = true
	}
	// An absent OLLAMA_HOST means the service binds locally.
	if expose := hostExposes(env["OLLAMA_HOST"]); expose != settings.Expose {
		settings.Expose = expose
		changed = true
	}
	if v, ok := env["OLLAMA_CONTEXT_LENGTH"]; ok {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 && n != settings.ContextLength {
			settings.ContextLength = n
			changed = true
		}
	}
	// The selected service is authoritative: an unset OLLAMA_ORIGINS means no
	// wildcard, so a value imported from another service must not survive.
	if allow := originsAllowAny(env["OLLAMA_ORIGINS"]); allow != settings.Browser {
		settings.Browser = allow
		changed = true
	}
	var disableCloud *bool
	if v, ok := env["OLLAMA_NO_CLOUD"]; ok {
		if disabled, err := strconv.ParseBool(strings.TrimSpace(v)); err == nil && disabled && !cloudDisabled {
			disableCloud = &disabled
		}
	}
	return settings, disableCloud, changed
}

// originsAllowAny reports whether the origin list contains the wildcard entry.
// The backend splits OLLAMA_ORIGINS on commas, and extension patterns such as
// chrome-extension://* are not a wildcard.
func originsAllowAny(origins string) bool {
	for _, origin := range strings.Split(origins, ",") {
		if strings.TrimSpace(origin) == "*" {
			return true
		}
	}
	return false
}

func hostExposes(host string) bool {
	if host == "" {
		return false
	}
	if strings.HasPrefix(host, "unix://") {
		return false
	}
	h := host
	if strings.Contains(host, "://") {
		u, err := url.Parse(host)
		if err != nil || u.Scheme == "unix" {
			return false
		}
		h = u.Host
	}
	if hostPart, _, err := net.SplitHostPort(h); err == nil {
		h = hostPart
	}
	h = strings.Trim(h, "[]")
	if h == "" {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return !ip.IsLoopback()
	}
	return false
}
