//go:build linux

// Command linux-app runs the Ollama desktop UI on Linux.
//
// It serves the same React UI as the macOS and Windows apps and opens it in a
// native GTK/WebKitGTK window. Use --browser to open it in the default browser
// instead. Desktop integrations are follow-ups.
//
// Building this command requires the embedded UI:
//
//	go generate ./app/ui
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/pkg/browser"

	appstore "github.com/ollama/ollama/app/store"
	apptools "github.com/ollama/ollama/app/tools"
	appui "github.com/ollama/ollama/app/ui"
	appresponses "github.com/ollama/ollama/app/ui/responses"
	"github.com/ollama/ollama/app/webview"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/internal/tray"
)

func main() {
	port := flag.Int("port", 0, "Port to listen on (0 picks a free port)")
	browserMode := flag.Bool("browser", false, "Open the UI in the default browser instead of a native window")
	noOpen := flag.Bool("no-open", false, "In browser mode, do not open the default browser")
	hidden := flag.Bool("hidden", false, "Start with the window hidden in the tray")
	installAutostart := flag.Bool("install-autostart", false, "Install the app in the desktop autostart directory")
	removeAutostart := flag.Bool("remove-autostart", false, "Remove the app from the desktop autostart directory")
	installDesktop := flag.Bool("install-desktop", false, "Install the launcher entry and icon for the current user")
	removeDesktop := flag.Bool("remove-desktop", false, "Remove the launcher entry and icon for the current user")
	flag.Parse()

	if *port < 0 || *port > 65535 {
		log.Fatal("--port must be between 0 and 65535")
	}
	// The Ollama service may keep its signing key in a root-owned directory.
	// The app signs cloud requests with the desktop user's own identity.
	if created, err := auth.EnsureKeypair(); err != nil {
		slog.Warn("could not initialize the signing key", "error", err)
	} else if created {
		slog.Info("generated a new signing key")
	}
	if *installAutostart {
		if err := setAutostart(true); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *removeAutostart {
		if err := setAutostart(false); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *installDesktop {
		if err := installDesktopEntry(true); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *removeDesktop {
		if err := installDesktopEntry(false); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *browserMode {
		if err := runBrowser(*port, !*noOpen); err != nil {
			log.Fatal(err)
		}
		return
	}
	if err := runWindow(*port, *hidden); err != nil {
		log.Fatal(err)
	}
}

func runWindow(port int, hidden bool) error {
	st := &appstore.Store{}
	mgr := tray.NewManager("")
	child := newAppServer(st, false)
	mgr.SetAppServer(child)
	var applies sync.WaitGroup
	var applyMu sync.Mutex
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		done := make(chan struct{})
		go func() {
			applies.Wait()
			close(done)
		}()
		select {
		case <-done:
		case <-ctx.Done():
		}
		_ = child.Close(ctx)
	}()
	restart := func() {
		applies.Add(1)
		go func() {
			defer applies.Done()
			// Re-read the store under the lock so a stale snapshot cannot
			// overwrite the newest policy.
			applyMu.Lock()
			defer applyMu.Unlock()
			applySettings(st, mgr)
		}()
	}
	syncSettings(st, mgr)
	srv, base, login, err := startServer(port, st, mgr, restart)
	if err != nil {
		return err
	}
	fmt.Printf("Ollama UI: %s\n", base)
	fmt.Printf("Open this URL to sign in: %s\n", login)

	setProgramName()
	wv := webview.New(false)
	defer wv.Destroy()
	setWindowIcon(wv.Window())
	wv.SetTitle("Ollama")
	wv.SetSize(1360, 960, webview.HintNone)
	wv.SetSize(900, 660, webview.HintMin)
	wv.Init(`window.OLLAMA_PLATFORM = "linux"; window.OLLAMA_WEBSEARCH = true;`)

	var trayReady atomic.Bool
	var tearingDown atomic.Bool
	var terminateMu sync.Mutex
	running := false
	terminated := false
	pendingTerminate := false
	terminate := func() {
		terminateMu.Lock()
		defer terminateMu.Unlock()
		if terminated {
			return
		}
		if !running {
			// A signal can arrive before the loop starts; consume it below.
			pendingTerminate = true
			return
		}
		terminated = true
		wv.Terminate()
	}
	done := make(chan struct{})

	var fallbackTimer *time.Timer
	stopFallback := func() {
		if fallbackTimer != nil {
			fallbackTimer.Stop()
		}
	}
	_ = wv.Bind("ready", func() {
		stopFallback()
		if !hidden {
			showWindow(wv.Window())
		}
	})
	_ = wv.Bind("activateOllama", func() {
		showWindow(wv.Window())
	})
	_ = wv.Bind("close", func() {
		if trayReady.Load() {
			stopFallback()
			hideWindow(wv.Window())
			return
		}
		terminate()
	})
	_ = wv.Bind("zoomIn", func() {
		wv.SetZoom(wv.GetZoom() + 0.1)
	})
	_ = wv.Bind("zoomOut", func() {
		wv.SetZoom(wv.GetZoom() - 0.1)
	})
	_ = wv.Bind("zoomReset", func() {
		wv.SetZoom(1.0)
	})
	_ = wv.Bind("drag", func() {})
	_ = wv.Bind("doubleClick", func() {})
	_ = wv.Bind("selectFiles", func() {
		wv.Dispatch(func() {
			files := readFiles(chooseFiles(wv.Window(), "Select Files"))
			var payload any
			if len(files) > 0 {
				payload = files
			}
			data, _ := json.Marshal(payload)
			wv.Eval(fmt.Sprintf("window.__selectFilesCallback && window.__selectFilesCallback(%s)", data))
		})
	})
	_ = wv.Bind("selectModelsDirectory", func() {
		wv.Dispatch(func() {
			directory := chooseFolder(wv.Window(), "Select Model Directory", true)
			var payload any
			if directory != "" {
				payload = directory
			}
			data, _ := json.Marshal(payload)
			wv.Eval(fmt.Sprintf("window.__selectModelsDirectoryCallback && window.__selectModelsDirectoryCallback(%s)", data))
		})
	})
	_ = wv.Bind("selectWorkingDirectory", func() {
		wv.Dispatch(func() {
			directory := chooseFolder(wv.Window(), "Select Working Directory", true)
			var payload any
			if directory != "" {
				payload = directory
			}
			data, _ := json.Marshal(payload)
			wv.Eval(fmt.Sprintf("window.__selectWorkingDirectoryCallback && window.__selectWorkingDirectoryCallback(%s)", data))
		})
	})
	_ = wv.Bind("setOnboardingWindow", func(enabled bool) {
		wv.Dispatch(func() {
			if enabled {
				wv.SetSize(900, 660, webview.HintFixed)
				return
			}
			wv.SetSize(1360, 960, webview.HintNone)
			wv.SetSize(900, 660, webview.HintMin)
		})
	})

	var installService func(context.Context) error
	if mgr.CanInstallService() {
		installService = func(ctx context.Context) error {
			settings, err := st.Settings()
			if err != nil {
				return err
			}
			cloudDisabled, err := st.CloudDisabled()
			if err != nil {
				return err
			}
			return mgr.InstallUserService(ctx, tray.ServiceSettings{
				Expose:        settings.Expose,
				Browser:       settings.Browser,
				Models:        settings.Models,
				ContextLength: settings.ContextLength,
				CloudDisabled: cloudDisabled,
			})
		}
	}

	dispatch := func(f func()) {
		if tearingDown.Load() {
			return
		}
		wv.Dispatch(f)
	}

	trayCtx, stopTray := context.WithCancel(context.Background())
	trayDone := make(chan struct{})
	defer func() {
		// Stop producers before the webview is destroyed. The tray goroutine
		// can still be dispatching callbacks when the window closes.
		tearingDown.Store(true)
		stopTray()
		select {
		case <-trayDone:
		case <-time.After(2 * time.Second):
		}
	}()
	go func() {
		defer close(trayDone)
		err := tray.Run(trayCtx, mgr, tray.Options{
			Interval: 5 * time.Second,
			OnReady: func() {
				trayReady.Store(true)
				dispatch(func() { setHideOnClose(wv.Window()) })
			},
			App: &tray.AppCallbacks{
				Open: func(path string) {
					dispatch(func() {
						showWindow(wv.Window())
						wv.Eval(fmt.Sprintf(`history.pushState({}, '', %q); window.dispatchEvent(new PopStateEvent('popstate'));`, path))
					})
				},
				Quit:           terminate,
				InstallService: installService,
			},
		})
		if err != nil {
			slog.Warn("tray", "error", err)
			if hidden {
				dispatch(func() { showWindow(wv.Window()) })
			}
		}
	}()

	go func() {
		mode, readOnly := mgr.SettingsState(context.Background())
		if mode != tray.ModeApp || readOnly {
			return
		}
		if err := child.Start(context.Background()); err != nil {
			slog.Warn("could not start app-managed server", "error", err)
		}
	}()

	hideWindow(wv.Window())
	wv.Navigate(login)
	if !hidden {
		// Show the window even if the UI's ready binding does not fire, so a
		// load error cannot leave a hidden process behind.
		fallbackTimer = time.AfterFunc(2*time.Second, func() {
			dispatch(func() { showWindow(wv.Window()) })
		})
		defer fallbackTimer.Stop()
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		select {
		case <-ctx.Done():
			terminate()
		case <-done:
		}
	}()

	terminateMu.Lock()
	running = true
	pending := pendingTerminate
	if pending {
		terminated = true
		pendingTerminate = false
	}
	terminateMu.Unlock()
	if pending {
		wv.Terminate()
	}
	wv.Run()
	terminateMu.Lock()
	running = false
	terminateMu.Unlock()
	close(done)
	return shutdownServer(srv)
}

func runBrowser(port int, open bool) error {
	st := &appstore.Store{}
	mgr := tray.NewManager("")
	child := newAppServer(st, false)
	mgr.SetAppServer(child)
	var applies sync.WaitGroup
	var applyMu sync.Mutex
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		done := make(chan struct{})
		go func() {
			applies.Wait()
			close(done)
		}()
		select {
		case <-done:
		case <-ctx.Done():
		}
		_ = child.Close(ctx)
	}()
	restart := func() {
		applies.Add(1)
		go func() {
			defer applies.Done()
			// Re-read the store under the lock so a stale snapshot cannot
			// overwrite the newest policy.
			applyMu.Lock()
			defer applyMu.Unlock()
			applySettings(st, mgr)
		}()
	}
	syncSettings(st, mgr)
	srv, base, login, err := startServer(port, st, mgr, restart)
	if err != nil {
		return err
	}
	fmt.Printf("Ollama UI: %s\n", base)
	go func() {
		mode, readOnly := mgr.SettingsState(context.Background())
		if mode != tray.ModeApp || readOnly {
			return
		}
		if err := child.Start(context.Background()); err != nil {
			slog.Warn("could not start app-managed server", "error", err)
		}
	}()
	if open {
		if err := browser.OpenURL(login); err != nil {
			slog.Warn("could not open the browser", "error", err)
			fmt.Printf("Open this URL to sign in: %s\n", login)
		}
	} else {
		fmt.Printf("Open this URL to sign in: %s\n", login)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	<-ctx.Done()
	return shutdownServer(srv)
}

func startServer(port int, st *appstore.Store, mgr *tray.Manager, restart func()) (*http.Server, string, string, error) {
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return nil, "", "", fmt.Errorf("listen: %w", err)
	}
	actualPort := ln.Addr().(*net.TCPAddr).Port
	token := uuid.NewString()
	srv := &http.Server{
		Handler: linuxUIHandler(token, st, mgr, restart),
	}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Warn("ui server", "error", err)
		}
	}()

	base := fmt.Sprintf("http://127.0.0.1:%d", actualPort)
	login := fmt.Sprintf("%s/__token?token=%s", base, token)
	return srv, base, login, nil
}

func shutdownServer(srv *http.Server) error {
	shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	return srv.Shutdown(shutdown)
}

func linuxUIHandler(token string, st *appstore.Store, mgr *tray.Manager, restart func()) http.Handler {
	server := &appui.Server{
		Token:        token,
		Store:        st,
		ToolRegistry: apptools.NewRegistry(),
		Logger:       slog.Default(),
		Restart:      restart,
		ServiceStatus: func() appresponses.ServiceStatus {
			mode, readOnly := mgr.SettingsState(context.Background())
			return appresponses.ServiceStatus{Mode: string(mode), ReadOnly: readOnly}
		},
	}
	app := server.Handler()

	mux := http.NewServeMux()
	mux.HandleFunc("/__token", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("token") != token {
			http.NotFound(w, r)
			return
		}
		http.SetCookie(w, &http.Cookie{
			Name:     "token",
			Value:    token,
			Path:     "/",
			HttpOnly: true,
			SameSite: http.SameSiteStrictMode,
		})
		http.Redirect(w, r, "/", http.StatusFound)
	})
	// The proxy routes are registered on the shared mux without the token
	// check. Gate them here so the loopback listener is not an open relay to
	// the upstream server for other local processes.
	gated := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			cookie, err := r.Cookie("token")
			if err != nil || cookie.Value != token {
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"error":"Token is required"}`))
				return
			}
		}
		app.ServeHTTP(w, r)
	})
	mux.Handle("/", gated)
	return mux
}

func applySettings(st *appstore.Store, mgr *tray.Manager) {
	settings, err := st.Settings()
	if err != nil {
		slog.Warn("could not read settings", "error", err)
		return
	}
	cloudDisabled, err := st.CloudDisabled()
	if err != nil {
		slog.Warn("could not read cloud setting", "error", err)
		return
	}

	err = mgr.ApplySettings(context.Background(), tray.ServiceSettings{
		Expose:        settings.Expose,
		Browser:       settings.Browser,
		Models:        settings.Models,
		ContextLength: settings.ContextLength,
		CloudDisabled: cloudDisabled,
	})
	switch {
	case errors.Is(err, tray.ErrSystemManaged):
		slog.Warn("settings saved, but Ollama is managed by the system service", "hint", "sudo systemctl restart ollama")
	case errors.Is(err, tray.ErrUnmanaged):
		slog.Warn("settings saved, but no Ollama user service is available")
	case err != nil:
		slog.Warn("could not apply settings", "error", err)
	default:
		slog.Info("applied settings")
	}
}

func syncSettings(st *appstore.Store, mgr *tray.Manager) {
	env, mode := mgr.ServiceEnvironment(context.Background())
	if env == nil {
		return
	}
	settings, err := st.Settings()
	if err != nil {
		slog.Warn("could not read settings for sync", "error", err)
		return
	}
	cloudDisabled, _, err := st.CloudStatus()
	if err != nil {
		// Keep syncing the other settings; just do not reconcile cloud.
		slog.Warn("could not read cloud setting for sync", "error", err)
		delete(env, "OLLAMA_NO_CLOUD")
	}

	settings, disableCloud, changed := mergeServiceEnvironment(settings, cloudDisabled, env)
	if disableCloud != nil {
		if err := st.SetCloudEnabled(!*disableCloud); err != nil {
			slog.Warn("could not save synced cloud setting", "error", err)
		} else {
			changed = true
		}
	}
	if !changed {
		return
	}
	if err := st.SetSettings(settings); err != nil {
		slog.Warn("could not save synced settings", "error", err)
		return
	}
	slog.Info("synced settings from the Ollama service", "mode", mode)
}

// mergeServiceEnvironment applies a service environment to the desktop
// settings. disableCloud is nil when the service has no opinion: an
// OLLAMA_NO_CLOUD=0 value must not clear the user's independent opt-out stored
// in ~/.ollama/server.json.
func mergeServiceEnvironment(settings appstore.Settings, cloudDisabled bool, env map[string]string) (appstore.Settings, *bool, bool) {
	changed := false
	if v := env["OLLAMA_MODELS"]; v != "" && v != settings.Models {
		settings.Models = v
		changed = true
	}
	// An absent OLLAMA_HOST means the service binds locally.
	if expose := hostExposes(env["OLLAMA_HOST"]); expose != settings.Expose {
		settings.Expose = expose
		changed = true
	}
	if v, ok := env["OLLAMA_CONTEXT_LENGTH"]; ok {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 && n != settings.ContextLength {
			settings.ContextLength = n
			changed = true
		}
	}
	// The selected service is authoritative: an unset OLLAMA_ORIGINS means no
	// wildcard, so a value imported from another service must not survive.
	if allow := originsAllowAny(env["OLLAMA_ORIGINS"]); allow != settings.Browser {
		settings.Browser = allow
		changed = true
	}
	var disableCloud *bool
	if v, ok := env["OLLAMA_NO_CLOUD"]; ok {
		if disabled, err := strconv.ParseBool(strings.TrimSpace(v)); err == nil && disabled && !cloudDisabled {
			disableCloud = &disabled
		}
	}
	return settings, disableCloud, changed
}

// originsAllowAny reports whether the origin list contains the wildcard entry.
// The backend splits OLLAMA_ORIGINS on commas, and extension patterns such as
// chrome-extension://* are not a wildcard.
func originsAllowAny(origins string) bool {
	for _, origin := range strings.Split(origins, ",") {
		if strings.TrimSpace(origin) == "*" {
			return true
		}
	}
	return false
}

func hostExposes(host string) bool {
	if host == "" {
		return false
	}
	if strings.HasPrefix(host, "unix://") {
		return false
	}
	h := host
	if strings.Contains(host, "://") {
		u, err := url.Parse(host)
		if err != nil || u.Scheme == "unix" {
			return false
		}
		h = u.Host
	}
	if hostPart, _, err := net.SplitHostPort(h); err == nil {
		h = hostPart
	}
	h = strings.Trim(h, "[]")
	if h == "" {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return !ip.IsLoopback()
	}
	return false
}

func setAutostart(enable bool) error {
	configDir, err := os.UserConfigDir()
	if err != nil {
		return err
	}
	path := filepath.Join(configDir, "autostart", "ollama-app.desktop")
	if !enable {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		fmt.Printf("Autostart removed: %s\n", path)
		return nil
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	content := fmt.Sprintf(`[Desktop Entry]
Type=Application
Name=Ollama
Comment=Ollama desktop app
Exec=%s --hidden
Icon=ollama
Terminal=false
StartupWMClass=Ollama-app
X-GNOME-Autostart-enabled=true
`, desktopQuote(exe))
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		return err
	}
	fmt.Printf("Autostart installed: %s\n", path)
	return nil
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
