package scripts

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// installer runs install.sh against a fake release. Only the stubs and the
// tools listed in newInstaller are on its PATH, so it can't reach the network or
// change the host.
type installer struct {
	root    string // install prefix
	release string // files served by the curl stub
	stubs   string
	log     string // URLs requested from the curl stub
}

func newInstaller(t *testing.T) *installer {
	t.Helper()
	dir := t.TempDir()
	in := &installer{
		root:    filepath.Join(dir, "root"),
		release: filepath.Join(dir, "release"),
		stubs:   filepath.Join(dir, "stubs"),
		log:     filepath.Join(dir, "curl.log"),
	}
	for _, d := range []string{in.root, in.release, in.stubs, filepath.Join(dir, "tmp")} {
		if err := os.Mkdir(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	for _, tool := range []string{
		"awk", "cat", "dirname", "grep", "gzip", "ln", "mkdir", "mktemp", "rm",
		"sed", "sha256sum", "sh", "tar", "tee", "xargs", "zstd",
	} {
		path, err := exec.LookPath(tool)
		if err != nil {
			t.Skipf("%s is not available", tool)
		}
		if err := os.Symlink(path, filepath.Join(in.stubs, tool)); err != nil {
			t.Fatal(err)
		}
	}

	in.stub(t, "id", `echo 0`)
	in.stub(t, "uname", `case "$1" in -s) echo Linux ;; -m) echo x86_64 ;; -r) echo 6.0.0 ;; esac`)
	in.stub(t, "install", `for dir; do :; done; mkdir -p "$dir"`)
	in.stub(t, "lspci", `exit 0`)
	in.stub(t, "curl", `
out=
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift ;;
        https://*) url="$1" ;;
    esac
    shift
done
echo "$url" >> "$CURL_LOG"
file="${url##*/}"
file="$RELEASE/${file%%\?*}"
[ -f "$file" ] || { echo "curl: (22) 404" >&2; exit 22; }
if [ -n "$out" ]; then cat "$file" > "$out"; else cat "$file"; fi
`)
	return in
}

func (in *installer) stub(t *testing.T, name, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(in.stubs, name), []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
}

func (in *installer) run(t *testing.T, env ...string) (string, error) {
	t.Helper()
	script, err := os.ReadFile("install.sh")
	if err != nil {
		t.Fatal(err)
	}

	// Install under the test directory instead of the host's /usr/local.
	const bindirs = "for BINDIR in /usr/local/bin /usr/bin /bin; do"
	if !bytes.Contains(script, []byte(bindirs)) {
		t.Fatalf("install.sh no longer contains %q", bindirs)
	}
	bin := filepath.Join(in.root, "bin")
	script = bytes.Replace(script, []byte(bindirs), []byte("for BINDIR in "+bin+"; do"), 1)

	cmd := exec.Command("/bin/sh")
	cmd.Stdin = bytes.NewReader(script)
	cmd.Env = append([]string{
		"PATH=" + in.stubs + ":" + bin,
		"TMPDIR=" + filepath.Join(filepath.Dir(in.root), "tmp"),
		"RELEASE=" + in.release,
		"CURL_LOG=" + in.log,
	}, env...)
	out, err := cmd.CombinedOutput()

	// Whatever the outcome, no downloads are left behind.
	for _, pattern := range []string{filepath.Join(in.root, ".ollama-install.*"), filepath.Join(filepath.Dir(in.root), "tmp", "*")} {
		if left, _ := filepath.Glob(pattern); len(left) > 0 {
			t.Errorf("temporary files left behind: %v", left)
		}
	}
	return string(out), err
}

// bundle adds an archive containing the given files to the release and returns
// its line in sha256sum.txt.
func (in *installer) bundle(t *testing.T, name string, files map[string]string) string {
	t.Helper()
	var tarball bytes.Buffer
	tw := tar.NewWriter(&tarball)
	for path, content := range files {
		if err := tw.WriteHeader(&tar.Header{Name: path, Mode: 0o755, Size: int64(len(content))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}

	var data []byte
	if strings.HasSuffix(name, ".tgz") {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		if _, err := zw.Write(tarball.Bytes()); err != nil {
			t.Fatal(err)
		}
		if err := zw.Close(); err != nil {
			t.Fatal(err)
		}
		data = buf.Bytes()
	} else {
		zw, err := zstd.NewWriter(nil)
		if err != nil {
			t.Fatal(err)
		}
		data = zw.EncodeAll(tarball.Bytes(), nil)
	}

	in.serve(t, name, data)
	return fmt.Sprintf("%x  ./%s\n", sha256.Sum256(data), name)
}

func (in *installer) serve(t *testing.T, name string, data []byte) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(in.release, name), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

// installOld puts an earlier version in place.
func (in *installer) installOld(t *testing.T) {
	t.Helper()
	for _, name := range []string{"bin/ollama", "lib/ollama/old.so"} {
		path := filepath.Join(in.root, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("old"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
}

func (in *installer) check(t *testing.T, name, want string) {
	t.Helper()
	got, err := os.ReadFile(filepath.Join(in.root, name))
	if want == "" {
		if !os.IsNotExist(err) {
			t.Errorf("%s = %q, %v; want it not to exist", name, got, err)
		}
		return
	}
	if err != nil || string(got) != want {
		t.Errorf("%s = %q, %v; want %q", name, got, err, want)
	}
}

const (
	baseBundle = "ollama-linux-amd64"
	rocmBundle = "ollama-linux-amd64-rocm"
)

var baseFiles = map[string]string{"bin/ollama": "new", "lib/ollama/new.so": "new"}

func TestInstallVerifiedBundle(t *testing.T) {
	for _, ext := range []string{".tar.zst", ".tgz"} {
		t.Run(ext, func(t *testing.T) {
			in := newInstaller(t)
			in.installOld(t)
			sum := in.bundle(t, baseBundle+ext, baseFiles)
			in.serve(t, "sha256sum.txt", []byte(strings.Repeat("0", 64)+"  ./"+rocmBundle+ext+"\n"+sum))

			out, err := in.run(t, "OLLAMA_VERSION=1.2.3")
			if err != nil {
				t.Fatalf("install failed: %v\n%s", err, out)
			}
			in.check(t, "bin/ollama", "new")
			in.check(t, "lib/ollama/new.so", "new")
			in.check(t, "lib/ollama/old.so", "")

			// The checksums have to come from the version being installed.
			urls, err := os.ReadFile(in.log)
			if err != nil {
				t.Fatal(err)
			}
			want := "https://ollama.com/download/sha256sum.txt?version=1.2.3\n" +
				"https://ollama.com/download/" + baseBundle + ext + "?version=1.2.3\n"
			if string(urls) != want {
				t.Errorf("requested:\n%swant:\n%s", urls, want)
			}
		})
	}
}

func TestInstallKeepsOldVersionWhenUnverified(t *testing.T) {
	const name = baseBundle + ".tar.zst"
	tests := []struct {
		name    string
		release func(t *testing.T, in *installer, sum string)
		wantErr string
	}{
		{
			name: "altered bundle",
			release: func(t *testing.T, in *installer, sum string) {
				in.serve(t, "sha256sum.txt", []byte(sum))
				in.bundle(t, name, map[string]string{"bin/ollama": "altered"})
			},
			wantErr: "Checksum verification failed for " + name,
		},
		{
			name: "truncated bundle",
			release: func(t *testing.T, in *installer, sum string) {
				in.serve(t, "sha256sum.txt", []byte(sum))
				if err := os.Truncate(filepath.Join(in.release, name), 20); err != nil {
					t.Fatal(err)
				}
			},
			wantErr: "Checksum verification failed for " + name,
		},
		{
			name: "missing bundle",
			release: func(t *testing.T, in *installer, sum string) {
				in.serve(t, "sha256sum.txt", []byte(sum))
				if err := os.Remove(filepath.Join(in.release, name)); err != nil {
					t.Fatal(err)
				}
			},
			wantErr: "Checksum verification failed for " + name,
		},
		{
			name:    "missing checksums",
			release: func(t *testing.T, in *installer, sum string) {},
			wantErr: "Unable to download the checksums",
		},
		{
			name: "bundle not in checksums",
			release: func(t *testing.T, in *installer, sum string) {
				in.serve(t, "sha256sum.txt", []byte(strings.ReplaceAll(sum, baseBundle, rocmBundle)))
			},
			wantErr: "No published checksum found for " + baseBundle,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := newInstaller(t)
			in.installOld(t)
			tt.release(t, in, in.bundle(t, name, baseFiles))

			out, err := in.run(t)
			if err == nil {
				t.Errorf("install succeeded:\n%s", out)
			}
			if !strings.Contains(out, tt.wantErr) {
				t.Errorf("output does not contain %q:\n%s", tt.wantErr, out)
			}
			in.check(t, "bin/ollama", "old")
			in.check(t, "lib/ollama/old.so", "old")
			in.check(t, "lib/ollama/new.so", "")
		})
	}
}

func TestInstallVerifiesROCmBundle(t *testing.T) {
	for _, altered := range []bool{false, true} {
		t.Run(fmt.Sprintf("altered=%t", altered), func(t *testing.T) {
			in := newInstaller(t)
			in.stub(t, "lspci", `[ "$2" = 1002: ] && echo AMD`)
			sums := in.bundle(t, baseBundle+".tar.zst", baseFiles)
			sums += in.bundle(t, rocmBundle+".tar.zst", map[string]string{"lib/ollama/rocm.so": "rocm"})
			in.serve(t, "sha256sum.txt", []byte(sums))
			want := "rocm"
			if altered {
				in.bundle(t, rocmBundle+".tar.zst", map[string]string{"lib/ollama/rocm.so": "altered"})
				want = ""
			}

			out, err := in.run(t)
			if (err != nil) != altered {
				t.Errorf("err = %v, altered = %t\n%s", err, altered, out)
			}
			in.check(t, "bin/ollama", "new")
			in.check(t, "lib/ollama/rocm.so", want)
		})
	}
}
