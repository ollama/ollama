//go:build windows || darwin || linux

package server

import (
	"context"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

func TestNew(t *testing.T) {
	tmpDir := t.TempDir()
	st := &store.Store{DBPath: filepath.Join(tmpDir, "db.sqlite")}
	defer st.Close() // Ensure database is closed before cleanup
	s := New(st, false)

	if s == nil {
		t.Fatal("expected non-nil server")
	}

	if s.bin == "" {
		t.Error("expected non-empty bin path")
	}
}

func TestServerCmd(t *testing.T) {
	os.Unsetenv("OLLAMA_HOST")
	os.Unsetenv("OLLAMA_ORIGINS")
	os.Unsetenv("OLLAMA_MODELS")
	var defaultModels string
	home, err := os.UserHomeDir()
	if err == nil {
		defaultModels = filepath.Join(home, ".ollama", "models")
		os.MkdirAll(defaultModels, 0o755)
	}

	tmpModels := t.TempDir()
	tests := []struct {
		name     string
		settings store.Settings
		want     []string
		dont     []string
	}{
		{
			name:     "default",
			settings: store.Settings{},
			want:     []string{"OLLAMA_MODELS=" + defaultModels},
			dont:     []string{"OLLAMA_HOST=", "OLLAMA_ORIGINS="},
		},
		{
			name:     "expose",
			settings: store.Settings{Expose: true},
			want:     []string{"OLLAMA_HOST=0.0.0.0", "OLLAMA_MODELS=" + defaultModels},
			dont:     []string{"OLLAMA_ORIGINS="},
		},
		{
			name:     "browser",
			settings: store.Settings{Browser: true},
			want:     []string{"OLLAMA_ORIGINS=*", "OLLAMA_MODELS=" + defaultModels},
			dont:     []string{"OLLAMA_HOST="},
		},
		{
			name:     "models",
			settings: store.Settings{Models: tmpModels},
			want:     []string{"OLLAMA_MODELS=" + tmpModels},
			dont:     []string{"OLLAMA_HOST=", "OLLAMA_ORIGINS="},
		},
		{
			name:     "inaccessible_models",
			settings: store.Settings{Models: "/nonexistent/external/drive/models"},
			want:     []string{},
			dont:     []string{"OLLAMA_MODELS="},
		},
		{
			name: "all",
			settings: store.Settings{
				Expose:  true,
				Browser: true,
				Models:  tmpModels,
			},
			want: []string{
				"OLLAMA_HOST=0.0.0.0",
				"OLLAMA_ORIGINS=*",
				"OLLAMA_MODELS=" + tmpModels,
			},
			dont: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpDir := t.TempDir()
			st := &store.Store{DBPath: filepath.Join(tmpDir, "db.sqlite")}
			defer st.Close() // Ensure database is closed before cleanup
			st.SetSettings(tt.settings)
			s := &Server{
				store: st,
			}

			cmd, err := s.cmd(t.Context())
			if err != nil {
				t.Fatalf("s.cmd() error = %v", err)
			}

			for _, want := range tt.want {
				found := false
				for _, env := range cmd.Env {
					if strings.HasPrefix(env, want) {
						found = true
						break
					}
				}
				if !found {
					t.Errorf("expected environment variable containing %s", want)
				}
			}

			for _, dont := range tt.dont {
				for _, env := range cmd.Env {
					if strings.HasPrefix(env, dont) {
						t.Errorf("unexpected environment variable: %s", env)
					}
				}
			}

			if cmd.Cancel == nil {
				t.Error("expected non-nil cancel function")
			}
		})
	}
}

func TestServerCmdCloudSettingEnv(t *testing.T) {
	tests := []struct {
		name          string
		envValue      string
		configContent string
		want          string
	}{
		{
			name: "default cloud enabled",
			want: "OLLAMA_NO_CLOUD=0",
		},
		{
			name:     "env disables cloud",
			envValue: "1",
			want:     "OLLAMA_NO_CLOUD=1",
		},
		{
			name:          "config disables cloud",
			configContent: `{"disable_ollama_cloud": true}`,
			want:          "OLLAMA_NO_CLOUD=1",
		},
		{
			name:     "invalid env disables cloud",
			envValue: "invalid",
			want:     "OLLAMA_NO_CLOUD=1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpHome := t.TempDir()
			t.Setenv("HOME", tmpHome)
			t.Setenv("USERPROFILE", tmpHome)
			t.Setenv("OLLAMA_NO_CLOUD", tt.envValue)

			if tt.configContent != "" {
				configDir := filepath.Join(tmpHome, ".ollama")
				if err := os.MkdirAll(configDir, 0o755); err != nil {
					t.Fatalf("mkdir config dir: %v", err)
				}
				configPath := filepath.Join(configDir, "server.json")
				if err := os.WriteFile(configPath, []byte(tt.configContent), 0o644); err != nil {
					t.Fatalf("write config: %v", err)
				}
			}

			st := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
			defer st.Close()

			s := &Server{store: st}
			cmd, err := s.cmd(t.Context())
			if err != nil {
				t.Fatalf("s.cmd() error = %v", err)
			}

			found := false
			for _, env := range cmd.Env {
				if env == tt.want {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("expected environment variable %q in command env", tt.want)
			}
		})
	}
}

func TestOllamaServeArgs(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want bool
	}{
		{
			name: "system ollama serve",
			args: []string{"ollama", "serve"},
			want: true,
		},
		{
			name: "relative path ollama serve",
			args: []string{"./ollama", "serve"},
			want: true,
		},
		{
			name: "serve after other flags",
			args: []string{"./ollama", "--verbose", "serve"},
			want: true,
		},
		{
			name: "start alias",
			args: []string{"ollama", "start"},
			want: true,
		},
		{
			name: "launch command",
			args: []string{"ollama", "launch", "opencode"},
			want: false,
		},
		{
			name: "run command with model named serve",
			args: []string{"ollama", "run", "serve"},
			want: false,
		},
		{
			name: "launch command with serve in passthrough args",
			args: []string{"ollama", "launch", "codex", "--", "-p", "serve"},
			want: false,
		},
		{
			name: "different executable",
			args: []string{"go", "run", "serve"},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ollamaServeArgs(tt.args); got != tt.want {
				t.Fatalf("ollamaServeArgs(%v) = %v, want %v", tt.args, got, tt.want)
			}
		})
	}
}

func TestGetInferenceInfo(t *testing.T) {
	tests := []struct {
		name             string
		log              string
		expComputes      []InferenceCompute
		expDefaultCtxLen int
	}{
		{
			name: "metal",
			log: `time=2025-06-30T09:23:07.374-07:00 level=DEBUG source=sched.go:108 msg="starting llm scheduler"
time=2025-06-30T09:23:07.416-07:00 level=INFO source=types.go:130 msg="inference compute" id=0 library=metal variant="" compute="" driver=0.0 name="" total="96.0 GiB" available="96.0 GiB"
time=2025-06-30T09:23:07.417-07:00 level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="96.0 GiB" default_num_ctx=262144
time=2025-06-30T09:25:56.197-07:00 level=DEBUG source=ggml.go:155 msg="key not found" key=general.alignment default=32
`,
			expComputes: []InferenceCompute{{
				Library: "metal",
				Driver:  "0.0",
				VRAM:    "96.0 GiB",
			}},
			expDefaultCtxLen: 262144,
		},
		{
			name: "cpu",
			log: `time=2025-07-01T17:59:51.470Z level=INFO source=gpu.go:377 msg="no compatible GPUs were discovered"
time=2025-07-01T17:59:51.470Z level=INFO source=types.go:130 msg="inference compute" id=0 library=cpu variant="" compute="" driver=0.0 name="" total="31.3 GiB" available="30.4 GiB"
time=2025-07-01T17:59:51.471Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="31.3 GiB" default_num_ctx=32768
[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
`,
			expComputes: []InferenceCompute{{
				Library: "cpu",
				Driver:  "0.0",
				VRAM:    "31.3 GiB",
			}},
			expDefaultCtxLen: 32768,
		},
		{
			name: "cuda1",
			log: `time=2025-07-01T19:33:43.162Z level=DEBUG source=amd_linux.go:419 msg="amdgpu driver not detected /sys/module/amdgpu"
releasing cuda driver library
time=2025-07-01T19:33:43.162Z level=INFO source=types.go:130 msg="inference compute" id=GPU-452cac9f-6960-839c-4fb3-0cec83699196 library=cuda variant=v12 compute=6.1 driver=12.7 name="NVIDIA GeForce GT 1030" total="3.9 GiB" available="3.9 GiB"
time=2025-07-01T19:33:43.163Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="3.9 GiB" default_num_ctx=4096
[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
`,
			expComputes: []InferenceCompute{{
				Library: "cuda",
				Variant: "v12",
				Compute: "6.1",
				Driver:  "12.7",
				Name:    "NVIDIA GeForce GT 1030",
				VRAM:    "3.9 GiB",
			}},
			expDefaultCtxLen: 4096,
		},
		{
			name: "frank",
			log: `time=2025-07-01T19:36:13.315Z level=INFO source=amd_linux.go:386 msg="amdgpu is supported" gpu=GPU-9abb57639fa80c50 gpu_type=gfx1030
		releasing cuda driver library
		time=2025-07-01T19:36:13.315Z level=INFO source=types.go:130 msg="inference compute" id=GPU-d6de3398-9932-6902-11ec-fee8e424c8a2 library=cuda variant=v12 compute=7.5 driver=12.8 name="NVIDIA GeForce RTX 2080 Ti" total="10.6 GiB" available="10.4 GiB"
		time=2025-07-01T19:36:13.315Z level=INFO source=types.go:130 msg="inference compute" id=GPU-9abb57639fa80c50 library=rocm variant="" compute=gfx1030 driver=6.3 name=1002:73bf total="16.0 GiB" available="1.3 GiB"
		time=2025-07-01T19:36:13.316Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="26.6 GiB" default_num_ctx=32768
		[GIN] 2025/07/01 - 18:00:09 | 200 |      50.263µs | 100.126.204.152 | HEAD     "/"
		`,
			expComputes: []InferenceCompute{
				{
					Library: "cuda",
					Variant: "v12",
					Compute: "7.5",
					Driver:  "12.8",
					Name:    "NVIDIA GeForce RTX 2080 Ti",
					VRAM:    "10.6 GiB",
				},
				{
					Library: "rocm",
					Compute: "gfx1030",
					Driver:  "6.3",
					Name:    "1002:73bf",
					VRAM:    "16.0 GiB",
				},
			},
			expDefaultCtxLen: 32768,
		},
		{
			name: "missing_default_context",
			log: `time=2025-06-30T09:23:07.374-07:00 level=DEBUG source=sched.go:108 msg="starting llm scheduler"
time=2025-06-30T09:23:07.416-07:00 level=INFO source=types.go:130 msg="inference compute" id=0 library=metal variant="" compute="" driver=0.0 name="" total="96.0 GiB" available="96.0 GiB"
time=2025-06-30T09:25:56.197-07:00 level=DEBUG source=ggml.go:155 msg="key not found" key=general.alignment default=32
`,
			expComputes: []InferenceCompute{{
				Library: "metal",
				Driver:  "0.0",
				VRAM:    "96.0 GiB",
			}},
			expDefaultCtxLen: 0, // No default context line, should return 0
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tmpDir := t.TempDir()
			serverLogPath = filepath.Join(tmpDir, "server.log")
			err := os.WriteFile(serverLogPath, []byte(tt.log), 0o644)
			if err != nil {
				t.Fatalf("failed to write log file %s: %s", serverLogPath, err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			info, err := GetInferenceInfo(ctx)
			if err != nil {
				t.Fatalf("failed to get inference info: %v", err)
			}
			if !reflect.DeepEqual(info.Computes, tt.expComputes) {
				t.Fatalf("computes mismatch\ngot:\n%#v\nwant:\n%#v", info.Computes, tt.expComputes)
			}
			if info.DefaultContextLength != tt.expDefaultCtxLen {
				t.Fatalf("default context length mismatch: got %d, want %d", info.DefaultContextLength, tt.expDefaultCtxLen)
			}
		})
	}
}

// The log may still be written as it's read.
func TestGetInferenceInfoLate(t *testing.T) {
	serverLogPath = filepath.Join(t.TempDir(), "server.log")
	gpu := `level=INFO msg="inference compute" id=0 library=CUDA variant="" compute="" driver=0.0 name="" total="12.0 GiB" available="12.0 GiB"` + "\n"
	if err := os.WriteFile(serverLogPath, []byte(gpu), 0o644); err != nil {
		t.Fatal(err)
	}
	time.AfterFunc(150*time.Millisecond, func() {
		os.WriteFile(serverLogPath, []byte(gpu+`level=INFO msg="vram-based default context" total_vram="12.0 GiB" default_num_ctx=4096`+"\n"), 0o644)
	})
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	info, err := GetInferenceInfo(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(info.Computes) != 1 || info.DefaultContextLength != 4096 {
		t.Errorf("read %+v", info)
	}
}

func TestGetInferenceInfoTimeout(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	tmpDir := t.TempDir()
	serverLogPath = filepath.Join(tmpDir, "server.log")
	err := os.WriteFile(serverLogPath, []byte("foo\nbar\nbaz\n"), 0o644)
	if err != nil {
		t.Fatalf("failed to write log file %s: %s", serverLogPath, err)
	}
	_, err = GetInferenceInfo(ctx)
	if err == nil {
		t.Fatal("expected timeout")
	}
	if !strings.Contains(err.Error(), "timeout") {
		t.Fatalf("unexpected error: %s", err)
	}
}

func TestSplitCommandLine(t *testing.T) {
	tests := []struct {
		name string
		line string
		want []string
	}{
		{"plain", "/usr/local/bin/ollama serve", []string{"/usr/local/bin/ollama", "serve"}},
		{"quoted path", `"/opt/Ollama App/ollama" serve`, []string{"/opt/Ollama App/ollama", "serve"}},
		{"escaped quote", `"C:\\Ollama\\ollama" serve`, []string{"C:\\Ollama\\ollama", "serve"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := splitCommandLine(tt.line); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("splitCommandLine(%q) = %#v, want %#v", tt.line, got, tt.want)
			}
		})
	}
}

func TestScanUsesLatestStartup(t *testing.T) {
	parser := newInferenceParser()
	log := `time=2025-07-01T10:00:00Z level=INFO source=types.go:130 msg="inference compute" id=0 library=cpu variant="" compute="" driver=0.0 name="" total="16.0 GiB" available="15.0 GiB"
time=2025-07-01T10:00:00Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="16.0 GiB" default_num_ctx=4096
time=2025-07-01T11:00:00Z level=INFO source=types.go:130 msg="inference compute" id=0 library=cuda variant=v12 compute=8.6 driver=12.8 name="NVIDIA RTX" total="24.0 GiB" available="23.0 GiB"
time=2025-07-01T11:00:00Z level=INFO source=routes.go:1721 msg="vram-based default context" total_vram="24.0 GiB" default_num_ctx=8192
`
	info := &InferenceInfo{}
	if !parser.scan(strings.NewReader(log), info) {
		t.Fatal("scan returned false")
	}
	if len(info.Computes) != 1 || info.Computes[0].Library != "cuda" {
		t.Errorf("computes = %#v, want the cuda block", info.Computes)
	}
	if info.DefaultContextLength != 8192 {
		t.Errorf("DefaultContextLength = %d, want 8192", info.DefaultContextLength)
	}
}

func TestSplitCommandLineKeepsWindowsBackslashes(t *testing.T) {
	line := `"C:\Ollama\ollama.exe" serve`
	want := []string{`C:\Ollama\ollama.exe`, "serve"}
	if got := splitCommandLine(line); !reflect.DeepEqual(got, want) {
		t.Errorf("splitCommandLine(%q) = %#v, want %#v", line, got, want)
	}
}

func TestServerCmdDoesNotInheritWildcard(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "0.0.0.0:11434")
	t.Setenv("OLLAMA_ORIGINS", "*")

	tmpDir := t.TempDir()
	st := &store.Store{DBPath: filepath.Join(tmpDir, "db.sqlite")}
	defer st.Close()
	if err := st.SetSettings(store.Settings{}); err != nil {
		t.Fatal(err)
	}
	s := &Server{store: st}

	cmd, err := s.cmd(t.Context())
	if err != nil {
		t.Fatalf("s.cmd() error = %v", err)
	}
	host, origins := "", ""
	for _, env := range cmd.Env {
		if strings.HasPrefix(env, "OLLAMA_HOST=") {
			host = env
		}
		if strings.HasPrefix(env, "OLLAMA_ORIGINS=") {
			origins = env
		}
	}
	if host != "OLLAMA_HOST=127.0.0.1:11434" {
		t.Errorf("OLLAMA_HOST = %q, want loopback with the same port", host)
	}
	if origins != "" {
		t.Errorf("inherited wildcard origins were kept: %q", origins)
	}
}

func TestRestrictedHost(t *testing.T) {
	tests := []struct {
		endpoint string
		want     string
		ok       bool
	}{
		{"http://0.0.0.0:11434", "127.0.0.1", true},
		{"http://127.0.0.1:11434", "", false},
		{"http://[::]:11434", "::1", true},
		{"http://[::1]:11434", "", false},
		{"http://:11434", "127.0.0.1", true},
		{"unix:///tmp/ollama.sock", "", false},
	}
	for _, tt := range tests {
		u, err := url.Parse(tt.endpoint)
		if err != nil {
			t.Fatal(err)
		}
		got, ok := restrictedHost(u)
		if got != tt.want || ok != tt.ok {
			t.Errorf("restrictedHost(%q) = (%q, %v), want (%q, %v)", tt.endpoint, got, ok, tt.want, tt.ok)
		}
	}
}

func TestServerCmdExposeIPv6(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "http://[::]:11434")
	tmpDir := t.TempDir()
	st := &store.Store{DBPath: filepath.Join(tmpDir, "db.sqlite")}
	defer st.Close()
	if err := st.SetSettings(store.Settings{Expose: true}); err != nil {
		t.Fatal(err)
	}
	s := &Server{store: st}
	cmd, err := s.cmd(t.Context())
	if err != nil {
		t.Fatalf("s.cmd() error = %v", err)
	}
	host := ""
	for _, env := range cmd.Env {
		if strings.HasPrefix(env, "OLLAMA_HOST=") {
			host = env
		}
	}
	if host != "OLLAMA_HOST=[::]:11434" {
		t.Errorf("OLLAMA_HOST = %q, want an IPv6 wildcard", host)
	}
}
