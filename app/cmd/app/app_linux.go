//go:build linux

package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/godbus/dbus/v5"

	"github.com/ollama/ollama/app/dialog"
	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/version"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/internal/tray"
)

// #include "window_linux.h"
import "C"

var appLogPath = filepath.Join(os.Getenv("HOME"), ".ollama", "logs", "app.log")

// The app is one instance for each session, which has this name on the bus.
const (
	busName = "com.ollama.App"
	busPath = dbus.ObjectPath("/com/ollama/App")
)

type instance struct{}

// Open is a second launch asking this one to show itself, at an ollama://
// link if it was given one.
func (instance) Open(link string) *dbus.Error {
	go func() {
		if link != "" {
			handleURLSchemeInCurrentInstance(link)
			return
		}
		openUI("/")
	}()
	return nil
}

// claimInstance reports whether this is the only instance. Otherwise it has
// the other one show itself, unless this one was to start out of sight.
func claimInstance(hidden bool, link string) bool {
	conn, err := dbus.SessionBus()
	if err != nil {
		slog.Warn("no session bus, so not checking for another instance", "error", err)
		return true
	}
	if err := conn.Export(instance{}, busPath, busName); err != nil {
		slog.Warn("could not listen for other instances", "error", err)
		return true
	}
	reply, err := conn.RequestName(busName, dbus.NameFlagDoNotQueue)
	if err != nil {
		slog.Warn("could not check for another instance", "error", err)
		return true
	}
	if reply == dbus.RequestNameReplyPrimaryOwner {
		return true
	}
	slog.Info("Ollama is already running")
	if !hidden || link != "" {
		if err := conn.Object(busName, busPath).Call(busName+".Open", 0, link).Err; err != nil {
			slog.Warn("could not reach the running instance", "error", err)
		}
	}
	return false
}

// prepareLaunch reports whether this instance should continue startup.
func prepareLaunch(opts launchOptions) bool {
	var link string
	for _, arg := range os.Args[1:] {
		switch {
		case arg == "--install-desktop", arg == "--remove-desktop":
			if err := installDesktopEntry(arg == "--install-desktop"); err != nil {
				fmt.Fprintln(os.Stderr, "Error:", err)
				os.Exit(1)
			}
			return false
		case strings.HasPrefix(arg, "ollama://"):
			link = arg
		}
	}
	if !claimInstance(opts.startHidden, link) {
		return false
	}
	// The Ollama service may keep its signing key where only it can read it.
	// The app signs cloud requests as the person at the computer.
	if created, err := auth.EnsureKeypair(); err != nil {
		slog.Warn("could not initialize the signing key", "error", err)
	} else if created {
		slog.Info("generated a new signing key")
	}
	return true
}

func osRun(_ func(), startHidden bool, link string) {
	if !C.initUI() {
		slog.Error("no display to show the window on")
		fmt.Fprintln(os.Stderr, "Error: Ollama needs a graphical session.")
		return
	}
	dialog.Available()

	ctx, stop := context.WithCancel(context.Background())
	done := make(chan struct{})
	opts := tray.Options{
		OnReady: func() { hideOnClose.Store(true) },
		App: &tray.AppCallbacks{
			Open: openUI,
			Quit: quit,
		},
	}
	if ollamaServer.mgr.CanInstallService() {
		opts.App.InstallService = ollamaServer.installService
	}
	go func() {
		defer close(done)
		if err := tray.Run(ctx, ollamaServer.mgr, opts); err != nil {
			slog.Warn("no tray icon, so closing the window quits", "error", err)
			if startHidden {
				openUI("/")
			}
		}
		hideOnClose.Store(false)
	}()

	// A link opens the window itself.
	if !startHidden && link == "" {
		openUI("/")
	}
	C.runUI()

	stop()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
	}
}

func quit() {
	C.quitUI()
}

func runInBackground() {
	exe, err := os.Executable()
	if err != nil {
		slog.Error("failed to get executable path", "error", err)
		os.Exit(1)
	}
	cmd := exec.Command(exe, "hidden")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		slog.Error("failed to run Ollama", "exe", exe, "error", err)
		os.Exit(1)
	}
}

func logStartup() {
	exe, _ := os.Executable()
	slog.Info("starting Ollama", "app", exe, "version", version.Version)
}

// revealCommand shows a folder, or the folder a file is in, in the file
// manager.
func revealCommand(path string, folder bool) *exec.Cmd {
	if !folder {
		path = filepath.Dir(path)
	}
	return exec.Command("xdg-open", path)
}

// openLicenses opens the notices installed beside this copy of the app.
func openLicenses() error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	path := filepath.Join(filepath.Dir(exe), "..", "share", "doc", "ollama-app", licensesFile)
	if _, err := os.Stat(path); err != nil {
		return err
	}
	cmd := exec.Command("xdg-open", path)
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}

// autostart is the login item: an entry in the XDG autostart folder.
type autostart struct{ path, exe string }

func systemLoginItem() ui.LoginItem {
	exe, err := os.Executable()
	if err != nil {
		return nil
	}
	// go run's binary won't be there at the next login.
	if strings.HasPrefix(exe, os.TempDir()+string(filepath.Separator)) {
		return nil
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		return nil
	}
	return autostart{path: filepath.Join(dir, "autostart", "ollama-app.desktop"), exe: exe}
}

func (a autostart) Status() (ui.LoginStatus, error) {
	data, err := os.ReadFile(a.path)
	if errors.Is(err, fs.ErrNotExist) {
		return ui.LoginStatus{}, nil
	} else if err != nil {
		return ui.LoginStatus{}, err
	}
	// Desktops turn an entry off by hiding it.
	off := strings.Contains(string(data), "\nHidden=true") ||
		strings.Contains(string(data), "\nX-GNOME-Autostart-enabled=false")
	return ui.LoginStatus{Enabled: !off}, nil
}

func (a autostart) SetEnabled(on bool) error {
	if !on {
		if err := os.Remove(a.path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(a.path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(a.path, []byte(autostartEntry(a.exe)), 0o644)
}

func autostartEntry(exe string) string {
	return fmt.Sprintf(`[Desktop Entry]
Type=Application
Name=Ollama
Comment=Ollama desktop app
Exec=%s --login
Icon=ollama
Terminal=false
StartupWMClass=Ollama-app
X-GNOME-Autostart-enabled=true
`, desktopQuote(exe))
}

// Updates come from the package manager, and Linux has no symlink to make or
// other instance to hand a link to before startup.

func installSymlink() {}

func checkAndHandleExistingInstance(string) {}

func UpdateAvailable(string) error { return nil }

func installUpdate() {}

func LaunchNewApp() {}
