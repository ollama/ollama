//go:build linux

package service

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
)

// Mode describes how the Ollama server is running on this machine.
type Mode string

const (
	// ModeApp means Ollama is managed as a child process by the app.
	ModeApp Mode = "app"
	// ModeUser means Ollama is managed by the current user's systemd service.
	ModeUser Mode = "user"
	// ModeSystem means Ollama is managed by the system-wide systemd service.
	// The tray can only display information in this mode.
	ModeSystem Mode = "system"
	// ModeExternal means a local Ollama server is running outside systemd.
	// The tray can only display information in this mode.
	ModeExternal Mode = "external"
	// ModeRemote means the configured endpoint is not on this machine.
	// The tray can only display information in this mode.
	ModeRemote Mode = "remote"
	// ModeNone means no Ollama server is running and no service is available.
	ModeNone Mode = "none"
)

// RunningModel is a model currently loaded by the server.
type RunningModel struct {
	Name          string           `json:"name"`
	Size          int64            `json:"size"`
	SizeVRAM      int64            `json:"size_vram"`
	ContextLength int              `json:"context_length"`
	ExpiresAt     time.Time        `json:"expires_at"`
	Details       api.ModelDetails `json:"details"`
}

// Status is a point-in-time view of the Ollama server and its service.
type Status struct {
	Mode            Mode           `json:"mode"`
	CanManage       bool           `json:"can_manage"`
	Running         bool           `json:"running"`
	ServiceActive   bool           `json:"service_active"`
	Endpoint        string         `json:"endpoint"`
	Version         string         `json:"version,omitempty"`
	InstalledModels int            `json:"installed_models"`
	Models          []RunningModel `json:"models,omitempty"`
	Error           string         `json:"error,omitempty"`
}

// Summary returns a short human-readable description of the status.
func (s Status) Summary() string {
	switch s.Mode {
	case ModeApp:
		switch {
		case s.Running:
			return "running (app)"
		case s.ServiceActive:
			return "service active, API unavailable (app)"
		default:
			return "stopped (app)"
		}
	case ModeUser:
		switch {
		case s.Running:
			return "running (user service)"
		case s.ServiceActive:
			return "service active, API unavailable (user service)"
		default:
			return "stopped (user service)"
		}
	case ModeSystem:
		switch {
		case s.Running:
			return "running (system service, read-only)"
		case s.ServiceActive:
			return "service active, API unavailable (system service, read-only)"
		default:
			return "stopped (system service, read-only)"
		}
	case ModeExternal:
		if s.Running {
			return "running (external, read-only)"
		}
		return "external server (read-only)"
	case ModeRemote:
		if s.Running {
			return "running (remote, read-only)"
		}
		return "remote server unreachable (read-only)"
	default:
		if s.Running {
			return "running (read-only)"
		}
		return "not running"
	}
}

// Hint returns an explanation when the tray cannot manage the server.
func (s Status) Hint() string {
	switch s.Mode {
	case ModeSystem:
		if !s.ServiceActive {
			return "Ollama is managed by the system service; start it with: sudo systemctl start ollama"
		}
		return "Ollama is managed by the system service; start/stop is read-only here"
	case ModeExternal:
		return "Ollama is running outside the user service; start/stop is read-only here"
	case ModeRemote:
		return "The configured endpoint is remote; start/stop is read-only here"
	case ModeNone:
		if !s.CanManage {
			return "No manageable user service for this endpoint; start/stop is read-only here"
		}
	}
	return ""
}

// String returns a multi-line description suitable for 'ollama tray --status'.
func (s Status) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "Status: %s\n", s.Summary())
	fmt.Fprintf(&b, "Endpoint: %s\n", s.Endpoint)
	if s.Version != "" {
		fmt.Fprintf(&b, "Version: %s\n", s.Version)
	}
	if s.Running {
		fmt.Fprintf(&b, "Installed models: %d\n", s.InstalledModels)
	}
	if s.Error != "" {
		fmt.Fprintf(&b, "Error: %s\n", s.Error)
	}
	if s.Running {
		if len(s.Models) == 0 {
			b.WriteString("Running models: none\n")
		} else {
			b.WriteString("Running models:\n")
			for _, m := range s.Models {
				fmt.Fprintf(&b, "  %s", m.Name)
				if m.Size > 0 {
					fmt.Fprintf(&b, "  %s", format.HumanBytes(m.Size))
				}
				if gpu := GPULabel(m); gpu != "" {
					fmt.Fprintf(&b, "  %s", gpu)
				}
				if expires := ExpiresLabel(m); expires != "" {
					fmt.Fprintf(&b, "  %s", expires)
				}
				b.WriteString("\n")
			}
		}
	}
	if hint := s.Hint(); hint != "" {
		fmt.Fprintf(&b, "Note: %s\n", hint)
	}
	return b.String()
}

func GPULabel(m RunningModel) string {
	if m.Size <= 0 {
		return ""
	}
	if m.SizeVRAM <= 0 {
		return "CPU"
	}
	pct := int(float64(m.SizeVRAM)/float64(m.Size)*100 + 0.5)
	if pct > 100 {
		pct = 100
	}
	if pct == 100 {
		return "100% GPU"
	}
	return strconv.Itoa(pct) + "% GPU"
}

func ExpiresLabel(m RunningModel) string {
	if m.ExpiresAt.IsZero() {
		return ""
	}
	d := time.Until(m.ExpiresAt)
	if d <= 0 {
		return "expired"
	}
	return "expires in " + humanDuration(d)
}

func humanDuration(d time.Duration) string {
	d = d.Round(time.Second)
	if d < time.Minute {
		return d.String()
	}
	return d.Round(time.Minute).String()
}

// AppServer is an app-managed Ollama server process.
type AppServer interface {
	Start(context.Context) error
	Stop(context.Context) error
	Restart(context.Context) error
	Running() bool
	Serving() bool
}

// Manager probes and manages a local Ollama service.
type Manager struct {
	client      *api.Client
	endpoint    *url.URL
	execPath    string
	userSystemd bool
	appServer   AppServer

	serviceMu sync.Mutex
}

// SetAppServer links the tray to an app-managed server process.
func (m *Manager) SetAppServer(server AppServer) {
	m.appServer = server
}

// CanInstallService reports whether a per-user systemd service can be installed.
func (m *Manager) CanInstallService() bool {
	return m.userSystemd
}

// NewManager creates a Manager. execPath is the ollama binary to use when
// installing a user service; it may be empty to look it up automatically.
func NewManager(execPath string) *Manager {
	u := envconfig.ConnectableHost()
	if execPath == "" {
		if p, err := exec.LookPath("ollama"); err == nil {
			execPath = p
		} else if p, err := os.Executable(); err == nil {
			execPath = p
		}
	}
	if execPath != "" {
		if p, err := filepath.Abs(execPath); err == nil {
			execPath = p
		}
	}
	return &Manager{
		client:      api.NewClient(u, &http.Client{Timeout: 10 * time.Second}),
		endpoint:    u,
		execPath:    execPath,
		userSystemd: userSystemdAvailable(context.Background()),
	}
}

// Endpoint returns the URL used to reach the server.
func (m *Manager) Endpoint() string {
	return strings.TrimRight(m.endpoint.String(), "/")
}

// Status probes the server and the surrounding service.
func (m *Manager) Status(ctx context.Context) Status {
	ctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()

	st := Status{Endpoint: m.Endpoint(), Mode: ModeNone}

	remote := !isLocalEndpoint(m.endpoint)
	appRunning := m.appServer != nil && m.appServer.Running()
	canRunApp := m.appServer != nil
	svc := serviceInfo{}
	if !remote {
		svc = m.detectService(ctx)
		st.ServiceActive = (svc.userActive && svc.userMatch) || (svc.systemActive && svc.systemMatch) || appRunning
	}

	// An API that answers is more authoritative than systemd state for
	// deciding whether something is actually running.
	if err := m.client.Heartbeat(ctx); err == nil {
		st.Running = true
		if v, err := m.client.Version(ctx); err == nil {
			st.Version = v
		}
		if ps, err := m.client.ListRunning(ctx); err == nil {
			st.Models = make([]RunningModel, 0, len(ps.Models))
			for _, m := range ps.Models {
				st.Models = append(st.Models, RunningModel{
					Name:          m.Name,
					Size:          m.Size,
					SizeVRAM:      m.SizeVRAM,
					ContextLength: m.ContextLength,
					ExpiresAt:     m.ExpiresAt,
					Details:       m.Details,
				})
			}
			sort.Slice(st.Models, func(i, j int) bool { return st.Models[i].Name < st.Models[j].Name })
		}
		if l, err := m.client.List(ctx); err == nil {
			st.InstalledModels = len(l.Models)
		}
	} else if !isConnectionRefused(err) {
		st.Error = err.Error()
	}

	st.Mode, st.CanManage = decideMode(svc, remote, st.Running, appRunning, canRunApp)
	return st
}

// SettingsState reports the service mode and whether settings can be applied
// by the app. It avoids the heavier model inventory calls used by Status.
func (m *Manager) SettingsState(ctx context.Context) (Mode, bool) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	mode, canManage := m.currentMode(ctx)
	if mode == ModeNone {
		// Starting a service is allowed, but there is nothing to apply
		// settings to until it exists.
		return mode, true
	}
	return mode, !canManage
}

func (m *Manager) currentMode(ctx context.Context) (Mode, bool) {
	remote := !isLocalEndpoint(m.endpoint)
	svc := serviceInfo{}
	if !remote {
		svc = m.detectService(ctx)
	}
	running := m.client.Heartbeat(ctx) == nil
	appServing := m.appServer != nil && m.appServer.Serving()
	appRunning := m.appServer != nil && m.appServer.Running()
	canRunApp := m.appServer != nil
	// Only grant app control when the child is the process that answers, or
	// when nothing answers yet and the supervisor is starting one.
	appOwns := appServing || (appRunning && !running)
	return decideMode(svc, remote, running, appOwns, canRunApp)
}

func decideMode(svc serviceInfo, remote, running, appRunning, canRunApp bool) (Mode, bool) {
	if remote {
		return ModeRemote, false
	}
	switch {
	case appRunning:
		return ModeApp, true
	case svc.userActive && svc.userMatch:
		return ModeUser, true
	case svc.systemActive && svc.systemMatch:
		return ModeSystem, false
	case running:
		// Something local is serving the API, but none of the services we
		// know about is active. Treat it as external and read-only.
		return ModeExternal, false
	case svc.userUnit && svc.userMatch:
		return ModeUser, true
	case svc.systemUnit && svc.systemMatch && svc.systemEnabled:
		// An enabled system unit will come back at boot; keep it read-only.
		return ModeSystem, false
	case svc.systemUnit && svc.systemMatch && !svc.systemEnabled:
		if canRunApp {
			return ModeApp, true
		}
		if svc.userSystemd {
			// A standalone tray can still install and start a user service.
			return ModeNone, true
		}
		return ModeNone, false
	case canRunApp:
		return ModeApp, true
	case svc.userSystemd:
		return ModeNone, true
	default:
		return ModeNone, false
	}
}

func isLocalEndpoint(u *url.URL) bool {
	host := u.Hostname()
	if host == "" {
		return true
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && (ip.IsLoopback() || ip.IsUnspecified())
}

// endpointMatches reports whether a service configured to listen on host would
// answer the manager's endpoint. An empty host means the Ollama default.
func endpointMatches(endpoint *url.URL, host string) bool {
	if endpoint == nil || endpoint.Scheme == "unix" {
		return false
	}
	if host == "" {
		host = "127.0.0.1:11434"
	}

	var unitHost, unitPort string
	if strings.Contains(host, "://") {
		u, err := url.Parse(host)
		if err != nil || u.Host == "" {
			return false
		}
		unitHost, unitPort = u.Hostname(), u.Port()
		if unitPort == "" {
			// Ollama binds the scheme default when no port is given.
			if u.Scheme == "https" {
				unitPort = "443"
			} else {
				unitPort = "80"
			}
		}
	} else if h, p, err := net.SplitHostPort(host); err == nil {
		unitHost, unitPort = h, p
	} else {
		// A bare host or address such as "127.0.0.1" or "0.0.0.0".
		unitHost = host
	}

	port := endpoint.Port()
	if port == "" {
		port = "11434"
	}
	if unitPort == "" {
		unitPort = "11434"
	}
	if unitPort != port {
		return false
	}

	unitHost = normalizeHost(unitHost)
	hostName := normalizeHost(endpoint.Hostname())
	if unitHost == "" || unitHost == "0.0.0.0" || unitHost == "::" {
		return true
	}
	if unitHost == hostName {
		return true
	}
	a, b := net.ParseIP(unitHost), net.ParseIP(hostName)
	return a != nil && b != nil && a.Equal(b)
}

func normalizeHost(host string) string {
	host = strings.TrimSpace(host)
	host = strings.Trim(host, "[]")
	if strings.EqualFold(host, "localhost") {
		return "127.0.0.1"
	}
	return host
}

func isConnectionRefused(err error) bool {
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	return strings.Contains(strings.ToLower(err.Error()), "connection refused")
}
