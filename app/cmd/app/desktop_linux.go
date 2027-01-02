//go:build linux

package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/app/assets"
)

var pngSignature = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}

// dataHome returns the base directory for user-installed desktop entries and
// icons, following the XDG Base Directory specification.
func dataHome() (string, error) {
	if dir := os.Getenv("XDG_DATA_HOME"); dir != "" {
		return dir, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".local", "share"), nil
}

// desktopEntry renders the launcher entry used for user installs.
func desktopEntry(exe string) string {
	return fmt.Sprintf(`[Desktop Entry]
Type=Application
Name=Ollama
Comment=Ollama desktop app
Exec=%s %%u
MimeType=x-scheme-handler/ollama;
Icon=ollama
Terminal=false
Categories=Utility;Development;
StartupWMClass=Ollama-app
StartupNotify=true
`, desktopQuote(exe))
}

// appIconPNG extracts the 256x256 PNG image from the embedded icon so the
// desktop icon theme can resolve "ollama".
func appIconPNG() ([]byte, error) {
	data, err := assets.GetIcon("app.ico")
	if err != nil {
		return nil, err
	}
	if len(data) < 6 || !bytes.Equal(data[:4], []byte{0, 0, 1, 0}) {
		return nil, errors.New("invalid icon file")
	}
	count := int(binary.LittleEndian.Uint16(data[4:6]))
	for i := range count {
		off := 6 + i*16
		if off+16 > len(data) {
			break
		}
		size := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		start := int(binary.LittleEndian.Uint32(data[off+12 : off+16]))
		if size < len(pngSignature) || start < 0 || start+size > len(data) {
			continue
		}
		if bytes.HasPrefix(data[start:start+size], pngSignature) {
			return data[start : start+size], nil
		}
	}
	return nil, errors.New("no png image in icon file")
}

// installDesktopEntry registers the launcher entry and icon for the current user so
// window managers can map the app_id to the Ollama icon. Packaged installs
// place the same files in /usr/share; this covers running the app directly.
func installDesktopEntry(enable bool) error {
	base, err := dataHome()
	if err != nil {
		return err
	}
	entryPath := filepath.Join(base, "applications", "ollama-app.desktop")
	iconPath := filepath.Join(base, "icons", "hicolor", "256x256", "apps", "ollama.png")

	if !enable {
		for _, path := range []string{entryPath, iconPath} {
			if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
				return err
			}
		}
		refreshDesktopCaches(base)
		fmt.Printf("Desktop entry removed: %s\n", entryPath)
		return nil
	}

	exe, err := os.Executable()
	if err != nil {
		return err
	}
	icon, err := appIconPNG()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(entryPath), 0o755); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(iconPath), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(entryPath, []byte(desktopEntry(exe)), 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(iconPath, icon, 0o644); err != nil {
		return err
	}
	refreshDesktopCaches(base)
	fmt.Printf("Desktop entry installed: %s\n", entryPath)
	return nil
}

// refreshDesktopCaches rebuilds the freedesktop caches when the helpers exist.
// Failures are ignored: desktops usually pick up the files anyway.
func refreshDesktopCaches(base string) {
	if path, err := exec.LookPath("update-desktop-database"); err == nil {
		_ = exec.Command(path, filepath.Join(base, "applications")).Run()
	}
	if path, err := exec.LookPath("gtk-update-icon-cache"); err == nil {
		_ = exec.Command(path, "-f", "-t", filepath.Join(base, "icons", "hicolor")).Run()
	}
}

func desktopQuote(s string) string {
	// Desktop Entry treats % as a field code, even inside quotes.
	s = strings.ReplaceAll(s, "%", "%%")
	if !strings.ContainsAny(s, " \t\n\"'\\$`") {
		return s
	}
	replacer := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "`", "\\`", "$", "\\$")
	return `"` + replacer.Replace(s) + `"`
}
