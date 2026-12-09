package agent

import (
	"archive/zip"
	"bytes"
	"embed"
	"io/fs"
	"os"
	"path/filepath"
)

//go:embed provider
var provider embed.FS

const providerArchive = "provider/agent-provider.zip"

func includesProvider() bool {
	_, err := fs.Stat(provider, providerArchive)
	return err == nil
}

func installProvider(dir string) (string, error) {
	archive, err := provider.ReadFile(providerArchive)
	if err != nil {
		return "", err
	}
	files, err := zip.NewReader(bytes.NewReader(archive), int64(len(archive)))
	if err != nil {
		return "", err
	}
	root := filepath.Join(dir, "provider")
	if err := os.CopyFS(root, files); err != nil {
		return "", err
	}
	return filepath.Join(root, "index.ts"), nil
}
