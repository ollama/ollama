//go:build windows || darwin

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ollama/ollama/app/auth"
	"github.com/ollama/ollama/app/logrotate"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
	"github.com/ollama/ollama/app/version"
)

var appStore *store.Store

// A session ending and a normal Quit can overlap. Both must wait for the
// same final save before the process goes away.
var closeChats = sync.OnceFunc(func() { page.Close() })

var debug = strings.EqualFold(os.Getenv("OLLAMA_DEBUG"), "true") || os.Getenv("OLLAMA_DEBUG") == "1"

var (
	fastStartup = false
	devMode     = false
)

type appMove int

const (
	CannotMove appMove = iota
	UserDeclinedMove
	MoveCompleted
	AlreadyMoved
	LoginSession
	PermissionDenied
	MoveError
)

func main() {
	startHidden := false
	atLogin := false
	var urlSchemeRequest string
	if len(os.Args) > 1 {
		for _, arg := range os.Args {
			// Handle URL scheme requests (Windows)
			if strings.HasPrefix(arg, "ollama://") {
				urlSchemeRequest = arg
				slog.Info("received URL scheme request", "url", arg)
				continue
			}
			switch arg {
			case "serve":
				fmt.Fprintln(os.Stderr, "serve command not supported, use ollama")
				os.Exit(1)
			case "version", "-v", "--version":
				fmt.Println(version.Version)
				os.Exit(0)
			case "background":
				// Retain the direct background command for older launchers.
				fmt.Fprintln(os.Stdout, "starting in background")
				runInBackground()
				os.Exit(0)
			case "--login":
				// Squirrel launches the app both at login and when the
				// launch agent is first enabled.
				atLogin, startHidden = true, true
			case "hidden", "-j", "--hide":
				// startHidden suppresses the UI on startup, and can be triggered multiple ways
				// On windows, path based via login startup detection
				// On MacOS via [NSApp isHidden] from `open -j -a /Applications/Ollama.app` or equivalent
				// On both via the "hidden" command line argument
				startHidden = true
			case "--fast-startup":
				// Skip optional steps like pending updates to start quickly for immediate use
				fastStartup = true
			case "-dev", "--dev":
				// Load the page from Vite for hot reload.
				devMode = true
			}
		}
	}

	level := slog.LevelInfo
	if debug {
		level = slog.LevelDebug
	}

	logrotate.Rotate(appLogPath)
	if _, err := os.Stat(filepath.Dir(appLogPath)); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(filepath.Dir(appLogPath), 0o755); err != nil {
			slog.Error(fmt.Sprintf("failed to create server log dir %v", err))
			return
		}
	}

	var logFile io.Writer
	var err error
	logFile, err = os.OpenFile(appLogPath, os.O_APPEND|os.O_WRONLY|os.O_CREATE, 0o755)
	if err != nil {
		slog.Error(fmt.Sprintf("failed to create server log %v", err))
		return
	}
	// Detect if we're a GUI app on windows, and if not, send logs to console as well
	if os.Stderr.Fd() != 0 {
		// Console app detected
		logFile = io.MultiWriter(os.Stderr, logFile)
	}

	handler := slog.NewTextHandler(logFile, &slog.HandlerOptions{
		Level:     level,
		AddSource: true,
		ReplaceAttr: func(_ []string, attr slog.Attr) slog.Attr {
			if attr.Key == slog.SourceKey {
				source := attr.Value.Any().(*slog.Source)
				source.File = filepath.Base(source.File)
			}
			return attr
		},
	})

	slog.SetDefault(slog.New(handler))
	logStartup()

	// On Windows, check if another instance is running and send URL to it
	// Do this after logging is set up so we can debug issues
	if runtime.GOOS == "windows" && urlSchemeRequest != "" {
		slog.Debug("checking for existing instance", "url", urlSchemeRequest)
		// This exits after forwarding the request when another instance is
		// running. First-instance requests are handled later by osRun, after the
		// Windows UI dependencies are initialized and from the primary thread.
		checkAndHandleExistingInstance(urlSchemeRequest)
	}

	// Detect if this is a first start after an upgrade, in
	// which case we need to do some cleanup
	skipMove := atLogin
	if _, err := os.Stat(updater.UpgradeMarkerFile); err == nil {
		slog.Debug("first start after upgrade")
		err = updater.DoPostUpgradeCleanup()
		if err != nil {
			slog.Error("failed to cleanup prior version", "error", err)
		}
		// We never prompt to move the app after an upgrade
		skipMove = true
		// Start hidden after updates to prevent UI from opening automatically
		startHidden = true
	}

	if !skipMove && !fastStartup {
		if maybeMoveAndRestart() == MoveCompleted {
			return
		}
	}

	// Check if another instance is already running
	if !handleExistingInstance(startHidden, atLogin) {
		return
	}

	// on macOS, offer the user to create a symlink
	// from /usr/local/bin/ollama to the app bundle
	installSymlink()

	st := &store.Store{}
	if devMode {
		if dbPath := strings.TrimSpace(os.Getenv("OLLAMA_APP_DB_PATH")); dbPath != "" {
			st.DBPath = dbPath
			slog.Debug("using development app database", "path", dbPath)
		}
	}
	appStore = st

	// In development the page comes from Vite's dev server, with hot reload.
	if devMode {
		var conn net.Conn
		for _, addr := range []string{"127.0.0.1:5173", "localhost:5173"} {
			conn, err = net.DialTimeout("tcp", addr, 2*time.Second)
			if err == nil {
				conn.Close()
				break
			}
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "Error: Vite's dev server isn't running on port 5173.")
			fmt.Fprintln(os.Stderr, "Run 'npm run dev' in app/ui/app first.")
			os.Exit(1)
		}
	}

	// ctx is the app-level context that will be used to stop the app
	ctx, cancel := context.WithCancel(context.Background())

	// octx is the ollama server context that will be used to stop the ollama server
	octx, ocancel := context.WithCancel(ctx)

	done := make(chan error, 1)
	osrv := server.New(st, devMode)
	go func() {
		slog.Info("starting ollama server")
		done <- osrv.Run(octx)
	}()

	upd := &updater.Updater{Store: st}

	var login ui.LoginItem
	if !devMode {
		login = systemLoginItem()
	}
	var restarting sync.Mutex
	page, err = ui.New(ctx, ui.NewClient(), st, ui.Host{
		PickFolder: pickFolder,
		PickFiles:  pickFiles,
		SaveFile:   saveFile,
		Appearance: setAppearance,
		LoginItem:  login,
		RestartServer: func() {
			restarting.Lock()
			defer restarting.Unlock()
			ocancel()
			<-done
			octx, ocancel = context.WithCancel(ctx)
			go func() {
				done <- osrv.Run(octx)
			}()
		},
		AutoUpdate: func(on bool) {
			if !on {
				upd.CancelOngoingDownload()
				return
			}
			if updater.IsUpdatePending() || updater.UpdateDownloaded {
				UpdateAvailable("")
			} else {
				upd.TriggerImmediateCheck()
			}
		},
		Update: func() error {
			go installUpdate()
			return nil
		},
		Notify: notify,
		Reveal: reveal,
		Awake:  keepAwake,
	})
	if err != nil {
		slog.Error("failed to start the chats", "error", err)
		return
	}
	go page.Events.Pump(sendToPage)

	upd.StartBackgroundUpdaterChecker(ctx, UpdateAvailable)

	// Check for pending updates on startup (show tray notification if update is ready)
	if updater.IsUpdatePending() {
		// On Windows, the tray is initialized in osRun(). Calling UpdateAvailable
		// before that would dereference a nil tray callback.
		// TODO: refactor so the update check runs after platform init on all platforms.
		if runtime.GOOS == "windows" {
			slog.Debug("update pending on startup, deferring tray notification until tray initialization")
		} else {
			slog.Debug("update pending on startup, showing tray notification")
			UpdateAvailable("")
		}
	}

	if err := setupLoginItem(st, login); err != nil {
		slog.Warn("unable to set up startup at login", "error", err)
	}

	// capture SIGINT and SIGTERM signals and gracefully shutdown the app
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-signals
		slog.Info("received SIGINT or SIGTERM signal, shutting down")
		quit()
	}()

	if urlSchemeRequest != "" && runtime.GOOS != "windows" {
		go func() {
			handleURLSchemeInCurrentInstance(urlSchemeRequest)
		}()
	} else if urlSchemeRequest == "" {
		slog.Debug("no URL scheme request to handle")
	}

	osRun(cancel, startHidden, urlSchemeRequest)

	slog.Info("stopping the chats")
	closeChats()

	slog.Info("shutting down ollama server")
	cancel()
	<-done
}

// Register only on the first run. A missing login item on later launches
// means the person turned it off, either here or in the operating system.
func setupLoginItem(st *store.Store, item ui.LoginItem) error {
	if item == nil {
		return nil
	}
	done, err := st.HasCompletedFirstRun()
	if err != nil || done {
		return err
	}
	if err := st.SetHasCompletedFirstRun(true); err != nil {
		return err
	}
	return item.SetEnabled(true)
}

func runInitialWindowsUI(
	startHidden bool,
	urlSchemeRequest string,
	startHiddenFn func(),
	handleURLFn func(string),
	showUIFn func(string),
) {
	if urlSchemeRequest != "" {
		handleURLFn(urlSchemeRequest)
		return
	}
	if startHidden {
		startHiddenFn()
		return
	}
	// The chat, where onboarding happens too the first time.
	showUIFn("/")
}

func startHiddenTasks() {
	// If an upgrade is ready and we're in hidden mode, perform it at startup.
	// If we're not in hidden mode, we want to start as fast as possible and not
	// slow the user down with an upgrade.
	if updater.IsUpdatePending() {
		if fastStartup {
			// CLI triggered app startup use-case
			slog.Info("deferring pending update for fast startup")
		} else {
			// Check if auto-update is enabled before automatically upgrading
			settings, err := appStore.Settings()
			if err != nil {
				slog.Warn("failed to load settings for upgrade check", "error", err)
			} else if !settings.AutoUpdateEnabled {
				slog.Info("auto-update disabled, skipping automatic upgrade at startup")
				// Still show tray notification so user knows update is ready
				UpdateAvailable("")
				return
			}

			if err := updater.DoUpgradeAtStartup(); err != nil { //nolint:staticcheck,nolintlint // DoUpgradeAtStartup may always return non-nil on Windows
				slog.Info("unable to perform upgrade at startup", "error", err)
				// Make sure the restart to upgrade menu shows so we can attempt an interactive upgrade to get authorization
				UpdateAvailable("")
			} else {
				slog.Debug("launching new version...")
				// TODO - consider a timer that aborts if this takes too long and we haven't been killed yet...
				LaunchNewApp()
				os.Exit(0)
			}
		}
	}
}

// signedIn reports whether this computer is signed in to ollama.com.
func signedIn() bool {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	u, err := ui.NewClient().Whoami(ctx)
	return err == nil && u != nil && u.Name != ""
}

// handleConnectURLScheme fetches the connect URL and opens it in the browser
func handleConnectURLScheme() {
	if signedIn() {
		slog.Info("user is already logged in, opening app instead")
		openUI("/")
		return
	}

	connectURL, err := auth.BuildConnectURL("https://ollama.com")
	if err != nil {
		slog.Error("failed to build connect URL", "error", err)
		openInBrowser("https://ollama.com/connect")
		return
	}

	openInBrowser(connectURL)
}

// reveal shows a folder in Finder or File Explorer, or the folder a file is
// in. It never opens the file, or a folder that's an app.
func reveal(path string) error {
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	cmd := revealCommand(path, info.IsDir())
	if err := cmd.Start(); err != nil {
		return err
	}
	// Reap the helper without waiting for a File Explorer window to close.
	go func() { _ = cmd.Wait() }()
	return nil
}

// openInBrowser opens the specified URL in the default browser
func openInBrowser(url string) {
	var cmd string
	var args []string

	switch runtime.GOOS {
	case "windows":
		cmd = "rundll32"
		args = []string{"url.dll,FileProtocolHandler", url}
	case "darwin":
		cmd = "open"
		args = []string{url}
	default: // "linux", "freebsd", "openbsd", "netbsd"... should not reach here
		slog.Warn("unsupported OS for openInBrowser", "os", runtime.GOOS)
	}

	slog.Info("executing browser command", "cmd", cmd, "args", args)
	if err := exec.Command(cmd, args...).Start(); err != nil {
		slog.Error("failed to open URL in browser", "url", url, "cmd", cmd, "args", args, "error", err)
	}
}

// parseURLScheme parses an ollama:// URL and validates it
// Supports: ollama:// (open app), ollama://apps, and ollama://connect (OAuth).
func parseURLScheme(urlSchemeRequest string) (action string, err error) {
	parsedURL, err := url.Parse(urlSchemeRequest)
	if err != nil {
		return "", fmt.Errorf("invalid URL: %w", err)
	}

	// Check if this is a connect URL
	if parsedURL.Host == "connect" || strings.TrimPrefix(parsedURL.Path, "/") == "connect" {
		return "connect", nil
	}

	if parsedURL.Host == "apps" || strings.TrimPrefix(parsedURL.Path, "/") == "apps" {
		return "apps", nil
	}

	// Allow bare ollama:// or ollama:/// to open the app
	if (parsedURL.Host == "" && parsedURL.Path == "") || parsedURL.Path == "/" {
		return "", nil
	}

	return "", fmt.Errorf("unsupported ollama:// URL path: %s", urlSchemeRequest)
}

// handleURLSchemeInCurrentInstance processes URL scheme requests in the current instance
func handleURLSchemeInCurrentInstance(urlSchemeRequest string) {
	err := dispatchURLSchemeRequest(urlSchemeRequest, handleConnectURLScheme, func() {
		openUI("/")
	}, openAppsUI)
	if err != nil {
		slog.Error("failed to parse URL scheme request", "url", urlSchemeRequest, "error", err)
	}
}

func dispatchURLSchemeRequest(urlSchemeRequest string, connect, open, apps func()) error {
	action, err := parseURLScheme(urlSchemeRequest)
	if err != nil {
		return err
	}
	switch action {
	case "connect":
		connect()
	case "apps":
		apps()
	default:
		open()
	}
	return nil
}
