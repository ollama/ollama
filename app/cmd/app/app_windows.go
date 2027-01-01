//go:build windows || darwin

package main

import (
	"errors"
	"fmt"
	"log"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"syscall"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
	"github.com/ollama/ollama/app/version"
	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

var (
	appPath        = filepath.Join(os.Getenv("LOCALAPPDATA"), "Programs", "Ollama")
	appLogPath     = filepath.Join(os.Getenv("LOCALAPPDATA"), "Ollama", "app.log")
	ollamaPath     string
	DesktopAppName = "ollama app.exe"

	// updateFailure is set when this launch follows a failed manual update.
	updateFailure error
)

func init() {
	if len(os.Args) == 3 && os.Args[1] == updater.HelperFlag {
		if err := updater.RunHelper(os.Args[2], showUpdateProgress); err != nil {
			if os.Args[2] == "true" && errors.Is(err, updater.ErrRelaunchFailed) {
				showUpdateError(updateErrorMessage(err))
			}
			fmt.Fprintln(os.Stdout, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	updateFailure = updater.TakeInstallError()

	// With alternate install location use executable location
	exe, err := os.Executable()
	if err != nil {
		slog.Warn("error discovering executable directory", "error", err)
	} else {
		appPath = filepath.Dir(exe)
	}
	ollamaPath = filepath.Join(appPath, "ollama.exe")

	// Handle developer mode (go run ./cmd/app)
	if _, err := os.Stat(ollamaPath); err != nil {
		pwd, err := os.Getwd()
		if err != nil {
			slog.Warn("missing ollama.exe and failed to get pwd", "error", err)
			return
		}
		distAppPath := filepath.Join(pwd, "dist", "windows-"+runtime.GOARCH)
		distOllamaPath := filepath.Join(distAppPath, "ollama.exe")
		if _, err := os.Stat(distOllamaPath); err == nil {
			slog.Info("detected developer mode")
			appPath = distAppPath
			ollamaPath = distOllamaPath
		}
	}
}

// prepareLaunch focuses the existing instance when the user opens the app.
func prepareLaunch(opts launchOptions) bool {
	if focusExistingInstance(!opts.startHidden) {
		slog.Info("existing instance found, exiting")
		return false
	}
	return true
}

func installSymlink() {}

// appCallbacks is what the tray asks of the app.
type appCallbacks struct {
	tray atomic.Pointer[trayIcon] // set once the tray is up
}

var app = &appCallbacks{}

func (ac *appCallbacks) UIRun(path string) {
	openUI(path)
}

func (app *appCallbacks) Quit() {
	if t := app.tray.Load(); t != nil {
		t.Quit()
	}
	terminateUI()
}

func quit() {
	app.Quit()
}

// Keep the tray responsive while the helper verifies the installer.
// Only ask the UI thread to quit once the helper is ready to take over.
func prepareWindowsUpdate(prepare func() bool, requestQuit func()) {
	go func() {
		if prepare() {
			requestQuit()
		}
	}()
}

func (app *appCallbacks) EndSession() {
	// Windows can end the process as soon as WM_ENDSESSION returns.
	closeChats()
}

func (app *appCallbacks) DoUpdate(reopen string) {
	_ = desktopUpdate.start(reopen)
}

// The helper has verified Setup and is waiting for this process to exit.
func restartAfterUpdate(_ string) error {
	app.Quit()
	return nil
}

// useRealPixels keeps Windows from scaling what this goroutine shows or
// measures, until the function it returns is called. Otherwise messages look
// blurry and windows seem smaller on scaled displays.
func useRealPixels() func() {
	runtime.LockOSThread()
	previous, _, _ := procSetThreadDpiAwarenessContext.Call(dpiAwarenessPerMonitorV2)
	return func() {
		procSetThreadDpiAwarenessContext.Call(previous)
		runtime.UnlockOSThread()
	}
}

func showUpdateError(message string) {
	text, _ := windows.UTF16PtrFromString(message)
	title, _ := windows.UTF16PtrFromString("Ollama update")
	defer useRealPixels()()
	// Stay above our own window, which can finish loading after this opens.
	_, _ = windows.MessageBox(0, text, title, mbIconWarning|mbSetForeground|mbTopmost)
}

func updateErrorMessage(err error) string {
	switch {
	case errors.Is(err, updater.ErrShutdownTimeout):
		return "Ollama took too long to close before updating. Please try again."
	case errors.Is(err, updater.ErrRelaunchFailed):
		return "Ollama couldn’t restart. Open Ollama again."
	default:
		return "Setup couldn’t finish installing the update. Please try again."
	}
}

// HandleURLScheme opens an ollama:// URL another instance was given.
func (app *appCallbacks) HandleURLScheme(urlScheme string) {
	handleURLSchemeInCurrentInstance(urlScheme)
}

func UpdateAvailable(ver string) error {
	go appUpdater.PrepareInstall()
	desktopUpdate.offer(ver)
	return nil
}

func setNativeUpdate(state ui.UpdateState, ver string) {
	if t := app.tray.Load(); t != nil {
		t.setUpdate(state, ver)
	}
	if state != ui.UpdateInstalling {
		onUI(false, func(w *pageWindow) { w.setUpdating(false) })
	}
}

// The progress window stands in for the app during an update. Keep the chat
// and the tray icon until it's on screen, in case it can't open.
func updateProgressShown() {
	if t := app.tray.Load(); t != nil {
		t.progressShown()
	}
	onUI(false, func(w *pageWindow) { w.setUpdating(true) })
}

func osRun(startUpdates func(), startHidden bool, urlSchemeRequest string) {
	tray, err := newTrayIcon(app)
	if err != nil {
		log.Fatalf("Failed to start: %s", err)
	}
	app.tray.Store(tray)

	// On windows, we run the final tasks in the main thread
	// before starting the tray event loop.  These final tasks
	// may trigger the UI, and must do that from the main thread.
	if !startHidden {
		// Determine if the process was started from a shortcut
		// ~\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Ollama
		const STARTF_TITLEISLINKNAME = 0x00000800
		var info windows.StartupInfo
		if err := windows.GetStartupInfo(&info); err != nil {
			slog.Debug("unable to retrieve startup info", "error", err)
		} else if info.Flags&STARTF_TITLEISLINKNAME == STARTF_TITLEISLINKNAME {
			linkPath := windows.UTF16PtrToString(info.Title)
			// The user's Startup folder can be redirected to a different path.
			dir, err := windows.KnownFolderPath(windows.FOLDERID_Startup, windows.KF_FLAG_DONT_VERIFY)
			if strings.Contains(linkPath, "Startup") || (err == nil && strings.EqualFold(filepath.Dir(linkPath), dir)) {
				startHidden = true
			}
		}
	}
	if !startHidden || urlSchemeRequest != "" {
		appUpdater.NotifyPending(UpdateAvailable)
	}
	runInitialWindowsUI(startHidden, urlSchemeRequest, func() {
		prepareWindowsUpdate(startHiddenTasks, app.Quit)
	}, handleURLSchemeInCurrentInstance, openUI)
	if updateFailure != nil {
		go showUpdateError(updateErrorMessage(updateFailure))
	}

	startUpdates()
	tray.Run() // This will block the main thread
}

type loginShortcut struct {
	source string
	path   string
}

func systemLoginItem() ui.LoginItem {
	// A development build must leave the installed app's shortcut alone.
	if _, err := os.Stat(filepath.Join(appPath, DesktopAppName)); errors.Is(err, os.ErrNotExist) {
		return nil
	}
	dir, err := windows.KnownFolderPath(windows.FOLDERID_Startup, windows.KF_FLAG_DONT_VERIFY)
	if err != nil {
		slog.Warn("unable to find Startup folder", "error", err)
		return nil
	}
	return loginShortcut{
		source: filepath.Join(appPath, "lib", "Ollama.lnk"),
		path:   filepath.Join(dir, "Ollama.lnk"),
	}
}

func (link loginShortcut) Status() (ui.LoginStatus, error) {
	info, err := os.Lstat(link.path)
	if errors.Is(err, os.ErrNotExist) {
		return ui.LoginStatus{}, nil
	}
	if err != nil {
		return ui.LoginStatus{}, err
	}
	if !info.Mode().IsRegular() {
		return ui.LoginStatus{}, fmt.Errorf("%s isn't a shortcut", link.path)
	}
	// Task Manager can disable the shortcut without removing it. Leave
	// that decision to Windows, even on first run and reset.
	const approved = `Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder`
	key, err := registry.OpenKey(registry.CURRENT_USER, approved, registry.QUERY_VALUE)
	if err == nil {
		defer key.Close()
		var data []byte
		data, _, err = key.GetBinaryValue(filepath.Base(link.path))
		// Windows marks disabled items with 3 or 7, enabled ones with 2 or 6.
		if err == nil && len(data) >= 4 && (data[0] == 3 || data[0] == 7) {
			return ui.LoginStatus{Locked: true}, nil
		}
	}
	if err != nil && !errors.Is(err, registry.ErrNotExist) {
		return ui.LoginStatus{}, err
	}
	return ui.LoginStatus{Enabled: true}, nil
}

func (link loginShortcut) SetEnabled(enabled bool) error {
	status, err := link.Status()
	if err != nil || status.Locked || status.Enabled == enabled {
		return err
	}
	if !enabled {
		return os.Remove(link.path)
	}
	// Only enabling needs the template supplied by the installer.
	data, err := os.ReadFile(link.source)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(link.path), 0o755); err != nil {
		return err
	}
	out, err := os.OpenFile(link.path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = out.Write(data)
	if closeErr := out.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		os.Remove(link.path)
	}
	return err
}

func openLicenses() error {
	path, err := windows.UTF16PtrFromString(filepath.Join(appPath, "lib", "ollama", licensesFile))
	if err != nil {
		return err
	}
	return windows.ShellExecute(0, nil, path, nil, nil, windows.SW_SHOWNORMAL)
}

// revealCommand shows a folder, or a file in its folder. File Explorer reads
// its command line its own way: only the path can be in quotes.
func revealCommand(path string, folder bool) *exec.Cmd {
	cmd := exec.Command("explorer.exe")
	line := `explorer.exe "` + path + `"`
	if !folder {
		line = `explorer.exe /select,"` + path + `"`
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{CmdLine: line}
	return cmd
}

func logStartup() {
	slog.Info("starting Ollama", "app", appPath, "version", version.Version, "OS", updater.UserAgentOS())
}

func runInBackground() {
	exe, err := os.Executable()
	if err != nil {
		slog.Error("failed to get executable path", "error", err)
		os.Exit(1)
	}
	cmd := exec.Command(exe, "hidden")
	if cmd != nil {
		err = cmd.Run()
		if err != nil {
			slog.Error("failed to run Ollama", "exe", exe, "error", err)
			os.Exit(1)
		}
	} else {
		slog.Error("failed to start Ollama", "exe", exe)
		os.Exit(1)
	}
}

// checkAndHandleExistingInstance checks if another instance is running and sends the URL to it
func checkAndHandleExistingInstance(urlSchemeRequest string) {
	if urlSchemeRequest == "" {
		return
	}

	// Try to send URL to existing instance
	if sendToExistingInstance(urlSchemeRequest) {
		os.Exit(0)
	}
}
