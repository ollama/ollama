//go:build linux

package tray

import (
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestDecideMode(t *testing.T) {
	tests := []struct {
		name       string
		svc        serviceInfo
		remote     bool
		running    bool
		appRunning bool
		canRunApp  bool
		wantMode   Mode
		wantManage bool
	}{
		{
			name:     "system service is read-only",
			svc:      serviceInfo{systemUnit: true, systemActive: true, systemMatch: true, systemEnabled: true},
			running:  true,
			wantMode: ModeSystem,
		},
		{
			name:       "user service is controllable",
			svc:        serviceInfo{userUnit: true, userActive: true, userMatch: true},
			running:    true,
			wantMode:   ModeUser,
			wantManage: true,
		},
		{
			name:     "external server is read-only",
			running:  true,
			wantMode: ModeExternal,
		},
		{
			name:       "stopped user service can start",
			svc:        serviceInfo{userUnit: true, userMatch: true},
			wantMode:   ModeUser,
			wantManage: true,
		},
		{
			name:     "stopped enabled system service is read-only",
			svc:      serviceInfo{systemUnit: true, systemMatch: true, systemEnabled: true},
			wantMode: ModeSystem,
		},
		{
			name:       "app server is controllable",
			appRunning: true,
			canRunApp:  true,
			wantMode:   ModeApp,
			wantManage: true,
		},
		{
			name:       "no service uses the app server",
			canRunApp:  true,
			wantMode:   ModeApp,
			wantManage: true,
		},
		{
			name:     "no service and no app server is read-only",
			wantMode: ModeNone,
		},
		{
			name:       "user systemd can bootstrap a service",
			svc:        serviceInfo{userSystemd: true},
			wantMode:   ModeNone,
			wantManage: true,
		},
		{
			name:       "disabled system unit can be replaced without the app",
			svc:        serviceInfo{userSystemd: true, systemUnit: true, systemMatch: true, systemEnabled: false},
			wantMode:   ModeNone,
			wantManage: true,
		},
		{
			name:       "disabled system service can be replaced by the app",
			svc:        serviceInfo{systemUnit: true, systemMatch: true, systemEnabled: false},
			canRunApp:  true,
			wantMode:   ModeApp,
			wantManage: true,
		},
		{
			name:     "disabled system service without the app is read-only",
			svc:      serviceInfo{systemUnit: true, systemMatch: true, systemEnabled: false},
			wantMode: ModeNone,
		},
		{
			name:     "external server wins over a disabled system service",
			svc:      serviceInfo{systemUnit: true, systemMatch: true, systemEnabled: false},
			running:  true,
			wantMode: ModeExternal,
		},
		{
			name:     "a unit for another endpoint is ignored",
			svc:      serviceInfo{userUnit: true, userMatch: false, systemUnit: true, systemMatch: false},
			wantMode: ModeNone,
		},
		{
			name:     "remote endpoint is read-only",
			remote:   true,
			running:  true,
			wantMode: ModeRemote,
		},
		{
			name:       "active user service wins over system service on another endpoint",
			svc:        serviceInfo{userUnit: true, userMatch: true, systemUnit: true, systemActive: true, systemMatch: false},
			wantMode:   ModeUser,
			wantManage: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mode, manage := decideMode(tt.svc, tt.remote, tt.running, tt.appRunning, tt.canRunApp)
			if mode != tt.wantMode || manage != tt.wantManage {
				t.Fatalf("decideMode() = (%s, %v), want (%s, %v)", mode, manage, tt.wantMode, tt.wantManage)
			}
		})
	}
}

func TestEndpointMatches(t *testing.T) {
	tests := []struct {
		name     string
		endpoint string
		host     string
		want     bool
	}{
		{"default", "http://127.0.0.1:11434", "", true},
		{"same port", "http://127.0.0.1:11434", "127.0.0.1:11434", true},
		{"different port", "http://127.0.0.1:11434", "127.0.0.1:11435", false},
		{"bind all", "http://127.0.0.1:11434", "0.0.0.0:11434", true},
		{"bind all bare", "http://127.0.0.1:11434", "0.0.0.0", true},
		{"localhost", "http://127.0.0.1:11434", "localhost:11434", true},
		{"bare loopback", "http://127.0.0.1:11434", "127.0.0.1", true},
		{"url value", "http://127.0.0.1:11434", "http://127.0.0.1:11434", true},
		{"url without port uses scheme default", "http://127.0.0.1:11434", "http://127.0.0.1", false},
		{"url without port on http", "http://127.0.0.1:80", "http://127.0.0.1", true},
		{"url without port on https", "https://127.0.0.1:443", "https://127.0.0.1", true},
		{"ipv6 loopback", "http://[::1]:11434", "[::1]:11434", true},
		{"unix endpoint", "unix:///tmp/ollama.sock", "127.0.0.1:11434", false},
		{"unix host", "http://127.0.0.1:11434", "unix:///tmp/ollama.sock", false},
		{"custom endpoint", "http://127.0.0.1:11435", "127.0.0.1:11435", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			u, err := url.Parse(tt.endpoint)
			if err != nil {
				t.Fatal(err)
			}
			if got := endpointMatches(u, tt.host); got != tt.want {
				t.Fatalf("endpointMatches(%q, %q) = %v, want %v", tt.endpoint, tt.host, got, tt.want)
			}
		})
	}
}

func TestHostFromEnvironment(t *testing.T) {
	tests := []struct {
		env  string
		want string
	}{
		{"", "127.0.0.1:11434"},
		{"PATH=/usr/bin", "127.0.0.1:11434"},
		{"PATH=/usr/bin OLLAMA_HOST=127.0.0.1:11435", "127.0.0.1:11435"},
		{"OLLAMA_HOST=\"0.0.0.0:11434\"", "0.0.0.0:11434"},
	}
	for _, tt := range tests {
		if got := hostFromEnvironment(tt.env); got != tt.want {
			t.Errorf("hostFromEnvironment(%q) = %q, want %q", tt.env, got, tt.want)
		}
	}
}

func TestUnitFile(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11435")
	t.Setenv("OLLAMA_MODELS", "/home/user/models")
	endpoint, err := url.Parse("http://127.0.0.1:11435")
	if err != nil {
		t.Fatal(err)
	}
	m := &Manager{execPath: "/usr/local/bin/ollama", endpoint: endpoint}
	unit := m.unitFile()
	for _, want := range []string{
		"ExecStart=/usr/local/bin/ollama serve",
		`Environment=OLLAMA_HOST=127.0.0.1:11435`,
		`Environment=OLLAMA_MODELS=/home/user/models`,
		"WantedBy=default.target",
	} {
		if !strings.Contains(unit, want) {
			t.Errorf("unit file missing %q:\n%s", want, unit)
		}
	}
}

func TestSystemdQuote(t *testing.T) {
	tests := []struct{ in, want string }{
		{"/usr/bin/ollama", "/usr/bin/ollama"},
		{"/opt/My Ollama/ollama", `"/opt/My Ollama/ollama"`},
		{`a"b`, `"a\"b"`},
		{"/opt/100%/ollama", `"/opt/100%%/ollama"`},
		{"", `""`},
	}
	for _, tt := range tests {
		if got := systemdQuote(tt.in); got != tt.want {
			t.Errorf("systemdQuote(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestGPUAndExpiryLabels(t *testing.T) {
	if got := gpuLabel(RunningModel{Size: 100, SizeVRAM: 0}); got != "CPU" {
		t.Errorf("gpuLabel CPU = %q", got)
	}
	if got := gpuLabel(RunningModel{Size: 100, SizeVRAM: 100}); got != "100% GPU" {
		t.Errorf("gpuLabel full = %q", got)
	}
	if got := gpuLabel(RunningModel{Size: 100, SizeVRAM: 50}); got != "50% GPU" {
		t.Errorf("gpuLabel half = %q", got)
	}
	if got := expiresLabel(RunningModel{ExpiresAt: time.Now().Add(5 * time.Minute)}); !strings.HasPrefix(got, "expires in ") {
		t.Errorf("expiresLabel = %q", got)
	}
	if got := expiresLabel(RunningModel{}); got != "" {
		t.Errorf("zero expiresLabel = %q", got)
	}
}

func TestTruncate(t *testing.T) {
	if got := truncate("hello", 3); got != "hel" {
		t.Errorf("truncate short limit = %q", got)
	}
	if got := truncate("hello world", 8); got != "hello..." {
		t.Errorf("truncate = %q", got)
	}
	if got := truncate("héllo", 10); got != "héllo" {
		t.Errorf("truncate unicode = %q", got)
	}
}
