package agentbundle

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ollama/ollama/envconfig"
)

//go:embed AGENT_LICENSE
var agentLicense []byte

func archive() string {
	arch := map[string]string{"amd64": "x64", "arm64": "arm64"}[runtime.GOARCH]
	name := "agent-" + runtime.GOOS + "-" + arch + ".tar.gz"
	if runtime.GOOS == "windows" {
		name = "agent-windows-" + arch + ".zip"
	}
	return "bin/" + runtime.GOOS + "-" + runtime.GOARCH + "/" + name
}

var ErrAgentUnavailable = errors.New("this build of Ollama doesn't include the agent runtime; run scripts/fetch_agent.sh and build again")

func Executable() (string, error) {
	if path := envconfig.Var("OLLAMA_AGENT"); path != "" {
		return path, nil
	}
	data, err := bin.ReadFile(archive())
	if err != nil {
		if path, err := exec.LookPath("pi"); err == nil {
			return path, nil
		}
		return "", ErrAgentUnavailable
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return unpack(data, filepath.Join(cache, "ollama", "agent", hex.EncodeToString(sum[:8])))
}

func unpack(data []byte, dir string) (string, error) {
	exe := filepath.Join(dir, "pi", "pi")
	if runtime.GOOS == "windows" {
		exe = filepath.Join(dir, "pi.exe")
	}
	if _, err := os.Stat(exe); err == nil {
		return exe, nil
	}

	if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp(filepath.Dir(dir), ".unpack-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)

	if strings.HasSuffix(archive(), ".zip") {
		err = unzip(data, tmp)
	} else {
		err = untar(data, tmp)
	}
	if err != nil {
		return "", fmt.Errorf("unpack pi: %w", err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "AGENT_LICENSE"), agentLicense, 0644); err != nil {
		return "", err
	}
	// A concurrent extraction may have populated dir.
	if err := os.Rename(tmp, dir); err != nil {
		if _, statErr := os.Stat(exe); statErr != nil {
			return "", err
		}
	}
	if _, err := os.Stat(exe); err != nil {
		return "", fmt.Errorf("pi isn't where its archive should put it: %w", err)
	}

	return exe, nil
}

func untar(data []byte, dir string) error {
	gz, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		path, err := inside(dir, h.Name)
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeDir:
			err = os.MkdirAll(path, 0o755)
		case tar.TypeReg:
			err = writeFile(path, tr, h.FileInfo().Mode())
		case tar.TypeSymlink:
			if _, err := inside(dir, filepath.Join(filepath.Dir(h.Name), h.Linkname)); err != nil {
				return err
			}
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				return err
			}
			err = os.Symlink(h.Linkname, path)
		default:
			err = fmt.Errorf("%s: unexpected entry type %c", h.Name, h.Typeflag)
		}
		if err != nil {
			return err
		}
	}
}

func unzip(data []byte, dir string) error {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return err
	}
	for _, f := range zr.File {
		path, err := inside(dir, f.Name)
		if err != nil {
			return err
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(path, 0o755); err != nil {
				return err
			}
			continue
		}
		r, err := f.Open()
		if err != nil {
			return err
		}
		err = writeFile(path, r, f.Mode())
		r.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func writeFile(path string, r io.Reader, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode.Perm()|0o600)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, r); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func inside(dir, name string) (string, error) {
	path := filepath.Join(dir, name)
	rel, err := filepath.Rel(dir, path)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(name) {
		return "", fmt.Errorf("%s is outside the archive", name)
	}
	return path, nil
}
