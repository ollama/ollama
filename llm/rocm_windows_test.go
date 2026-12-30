//go:build windows

package llm

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestWindowsROCmRuntimeDLLs(t *testing.T) {
	for _, tt := range []struct {
		name                      string
		bundledHIP, systemHIP     string
		bundledCOMGR, systemCOMGR string
		wantSystem                bool
	}{
		{"unversioned bundled COMGR", "10.0.3665", "10.0.3686", "", "3.5", true},
		{"newer COMGR", "10.0.3665", "10.0.3686", "3.4", "3.5", true},
		{"equal COMGR", "10.0.3665", "10.0.3686", "3.5", "3.5", true},
		{"older COMGR", "10.0.3665", "10.0.3686", "3.6", "3.5", false},
		{"missing COMGR", "10.0.3665", "10.0.3686", "", "missing", false},
		{"unversioned system COMGR", "10.0.3665", "10.0.3686", "3.5", "", false},
		{"older HIP", "10.0.3686", "10.0.3665", "", "3.5", false},
		{"equal HIP", "10.0.3665", "10.0.3665", "", "3.5", false},
		{"unversioned HIP", "10.0.3665", "", "", "3.5", false},
		{"different HIP major", "10.0.3665", "missing", "", "missing", false},
		{"driver only", "missing", "10.0.3686", "missing", "3.5", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bundled, system := t.TempDir(), t.TempDir()
			bundledHIP := filepath.Join(bundled, "amdhip64_7.dll")
			systemHIP := filepath.Join(system, "amdhip64_7.dll")
			versions := map[string]string{
				bundledHIP: tt.bundledHIP,
				systemHIP:  tt.systemHIP,
				filepath.Join(bundled, "amd_comgr_3.dll"): tt.bundledCOMGR,
				filepath.Join(system, "amd_comgr_3.dll"):  tt.systemCOMGR,
				filepath.Join(system, "amdhip64_6.dll"):   "10.0.4000",
				filepath.Join(system, "amd_comgr_2.dll"):  "2.9",
			}
			for path, version := range versions {
				if version != "missing" {
					if err := os.WriteFile(path, nil, 0o600); err != nil {
						t.Fatal(err)
					}
				}
			}
			got, comgr, err := windowsROCmRuntimeDLLs(bundled, system, func(path string) (windowsFileVersion, bool) {
				return parseWindowsFileVersionString(versions[path])
			})
			want := bundledHIP
			if tt.wantSystem {
				want = systemHIP
			}
			wantCOMGR := filepath.Join(filepath.Dir(want), "amd_comgr_3.dll")
			if err != nil || got != want || comgr != wantCOMGR {
				t.Fatalf("got (%q, %q, %v), want (%q, %q, nil)", got, comgr, err, want, wantCOMGR)
			}
		})
	}
}

func TestWindowsROCmLauncherEnv(t *testing.T) {
	t.Setenv(windowsROCmHIPEnv, "inherited")
	base, backend := t.TempDir(), t.TempDir()
	hip := filepath.Join(backend, "amdhip64_7.dll")
	// An unrelated copy in the base directory must not override the backend.
	for _, path := range []string{hip, filepath.Join(base, "amdhip64_7.dll"), filepath.Join(backend, "amd_comgr_3.dll")} {
		if err := os.WriteFile(path, nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct{ backend, want string }{
		{"ggml-hip.dll", hip},
		{"ggml-cuda.dll", ""},
	} {
		cmd := exec.Command(filepath.Join(base, "llama-server.exe"))
		SetupLlamaServerCommandEnv(cmd, cmd.Path, []string{base, backend}, map[string]string{
			"GGML_BACKEND_PATH": filepath.Join(backend, tc.backend),
		})
		var got string
		for _, kv := range cmd.Env {
			if key, value, _ := strings.Cut(kv, "="); strings.EqualFold(key, windowsROCmHIPEnv) {
				got = value
			}
		}
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.backend, got, tc.want)
		}
	}
}
