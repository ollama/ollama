package agentbundle

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func targz(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var b bytes.Buffer
	gz := gzip.NewWriter(&b)
	tw := tar.NewWriter(gz)
	for name, body := range files {
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o755, Size: int64(len(body)), Typeflag: tar.TypeReg}); err != nil {
			t.Fatal(err)
		}
		tw.Write([]byte(body))
	}
	tw.Close()
	gz.Close()
	return b.Bytes()
}

func TestUnpack(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("pi ships as a zip on Windows")
	}
	dir := filepath.Join(t.TempDir(), "agent-cache")
	exe, err := unpack(targz(t, map[string]string{"pi/pi": "#!/bin/sh\n", "pi/theme/dark.json": "{}"}), dir)
	if err != nil {
		t.Fatal(err)
	}
	if info, err := os.Stat(exe); err != nil || info.Mode()&0o111 == 0 || exe != filepath.Join(dir, "pi", "pi") {
		t.Fatalf("pi = %s, %v, %v", exe, info, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "pi", "theme", "dark.json")); err != nil {
		t.Fatal(err)
	}
	if again, err := unpack(nil, dir); err != nil || again != exe {
		t.Fatalf("second unpack = %s, %v", again, err)
	}

	if _, err := unpack(targz(t, map[string]string{"../escape": "x"}), filepath.Join(t.TempDir(), "bad")); err == nil {
		t.Fatal("unpacked an entry outside the folder")
	}
}
