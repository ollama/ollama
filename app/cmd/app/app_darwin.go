//go:build windows || darwin

package main

// #cgo CFLAGS: -x objective-c
// #cgo LDFLAGS: -framework Webkit -framework Cocoa -framework LocalAuthentication -framework ServiceManagement -framework UserNotifications
// #include "app_darwin.h"
// #include "../../updater/updater_darwin.h"
// typedef const char cchar_t;
import "C"

import (
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
	"github.com/ollama/ollama/app/version"
	"golang.org/x/sys/unix"
)

var appLogPath = filepath.Join(os.Getenv("HOME"), ".ollama", "logs", "app.log")

func isApp() bool {
	return appUpdater != nil && appUpdater.BundlePath() != ""
}

// StartUI shows the window at one of the app's paths, such as /settings.
//
//export StartUI
func StartUI(path *C.cchar_t) {
	openUI(C.GoString(path))
}

//export ShowUI
func ShowUI() {
	openUI("/")
}

//export StopUI
func StopUI() {
	closeUI()
}

//export CloseChats
func CloseChats() {
	closeChats()
}

//export StartUpdate
func StartUpdate() {
	_ = desktopUpdate.start(windowForUpdate())
}

//export darwinShowPendingUpdate
func darwinShowPendingUpdate() {
	appUpdater.NotifyPending(UpdateAvailable)
}

//export darwinStartHiddenTasks
func darwinStartHiddenTasks() {
	go func() {
		if !startHiddenTasks() {
			return
		}
		// The new copy signals us to quit through the normal chat shutdown path.
		if err := restartAfterUpdate(""); err != nil {
			slog.Error("relaunch after background update", "error", err)
		}
	}()
}

func init() {
	// Temporary code to mimic Squirrel ShipIt behavior
	if len(os.Args) > 2 {
		if os.Args[1] == "___launch___" {
			path := strings.TrimPrefix(os.Args[2], "file://")
			slog.Info("Ollama binary called as ShipIt - launching", "app", path)
			appName := C.CString(path)
			defer C.free(unsafe.Pointer(appName))
			C.launchApp(appName, nil, nil)
			slog.Info("other instance has been launched")
			time.Sleep(5 * time.Second)
			slog.Info("exiting with zero status")
			os.Exit(0)
		}
	}
}

// prepareLaunch reports whether this instance should continue startup.
func prepareLaunch(opts launchOptions) bool {
	return prepareMacLaunch(appUpdater.BundlePath(), opts)
}

func prepareMacLaunch(bundle string, opts launchOptions) bool {
	if bundle == "" {
		return true
	}
	if opts.atLogin {
		// RunAtLoad can fire as soon as the person enables startup.
		// Never take over from the app that registered the agent.
		running, err := darwinAppProcesses.discover()
		if err != nil {
			slog.Warn("unable to check for a running app at login", "error", err)
		}
		return len(running) == 0
	}

	// Respect Finder's "Keep Both" option, e.g. /Applications/Ollama 2.app.
	var running unix.Stat_t
	var fs unix.Statfs_t
	var moving bool
	if opts.allowMove && filepath.Ext(bundle) == ".app" && filepath.Dir(bundle) != filepath.Dir(updater.SystemWidePath) {
		// Remember the bundle before the prompt in case its path is reused.
		if err := unix.Lstat(bundle, &running); err != nil {
			slog.Warn("cannot identify running app", "error", err)
		} else if err := unix.Statfs(bundle, &fs); err != nil {
			slog.Warn("cannot identify app volume", "error", err)
		} else {
			moving = bool(C.askToMoveToApplications())
		}
	}

	lock, err := appMoveLock(moving)
	if errors.Is(err, unix.EWOULDBLOCK) {
		slog.Info("another instance is moving Ollama to Applications")
		return false
	}
	if err != nil {
		slog.Warn("could not check for an app move", "error", err)
	}
	var staged string
	if lock != nil {
		defer lock.Close()
		staged = stageAppForMove()
	}
	if staged == "" {
		// Keep normal startup permissive on a timeout.
		return !errors.Is(killOtherInstances(false), errNewerAppInstance)
	}
	if err := installStagedApp(staged, updater.SystemWidePath); err != nil {
		slog.Warn("could not install app", "error", err)
		return true
	}

	source, err := appMoveSource(bundle, &running, &fs)
	if err != nil {
		slog.Warn("leaving original app in place", "error", err)
	}
	path := C.CString(source)
	defer C.free(unsafe.Pointer(path))
	return !bool(C.launchInstalledApp(path, C.int(lock.Fd())))
}

// Older releases don't check the move lock. A Dock launch sends SIGUSR1
// and then SIGTERM five seconds later, even if we're still copying.
func stageAppForMove() string {
	handoff := make(chan os.Signal, 1)
	signal.Notify(handoff, syscall.SIGUSR1)
	defer signal.Stop(handoff)

	self, err := darwinProcessIdentityForPID(os.Getpid())
	if err != nil {
		slog.Warn("could not identify installer", "error", err)
		return ""
	}
	copied := make(chan string, 1)
	go func() {
		staged := C.stageAppForMove()
		defer C.free(unsafe.Pointer(staged))
		copied <- C.GoString(staged)
	}()
	return waitForAppCopy(self, darwinAppProcesses, copied, handoff)
}

func waitForAppCopy(self appProcessIdentity, controller appProcessController, copied <-chan string, handoff <-chan os.Signal) string {
	var retry <-chan time.Time
	for {
		select {
		case staged := <-copied:
			return staged
		case <-handoff:
		case <-retry:
		}

		// The handoff can arrive before the launch appears in NSWorkspace.
		retry = time.After(appSyncBarrierPollInterval)
		processes, err := controller.discover()
		if err != nil {
			slog.Warn("could not identify competing launch", "error", err)
			continue
		}
		for _, process := range processes {
			// Leave the already-running app alone until the copy succeeds.
			if !process.startedAfter(self) {
				continue
			}
			if err := controller.stop(process, appProcessStopGracefully); err != nil {
				slog.Warn("could not stop competing launch", "error", err)
				continue
			}
			retry = nil
		}
	}
}

// Hold the lock from confirmation through the Downloads prompt. A Dock
// launch must not signal the installer while it is waiting for the user.
func appMoveLock(moving bool) (*os.File, error) {
	path := filepath.Join(os.Getenv("HOME"), ".ollama", "app-move.lock")
	if moving {
		return os.OpenFile(path, os.O_CREATE|unix.O_EXLOCK|unix.O_NONBLOCK, 0o600)
	}

	// Query without taking a lock that could block a concurrent Move.
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	lock := unix.Flock_t{Type: unix.F_RDLCK}
	if err := unix.FcntlFlock(f.Fd(), unix.F_GETLK, &lock); err != nil {
		return nil, err
	}
	if lock.Type != unix.F_UNLCK {
		return nil, unix.EWOULDBLOCK
	}
	return nil, nil
}

// Clean up the displaced app before the Downloads permission prompt.
func installStagedApp(staged, destination string) error {
	defer func() {
		// RemoveAll opens the parent directory, and macOS can deny access
		// to TemporaryItems even though we own the replacement directory.
		if err := os.RemoveAll(staged); err != nil {
			slog.Warn("could not remove staged app", "error", err)
		} else if err := os.Remove(filepath.Dir(staged)); err != nil {
			slog.Warn("could not remove staging directory", "error", err)
		}
	}()

	executable := filepath.Join(staged, "Contents", "MacOS", "Ollama")
	info, err := os.Stat(executable)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0o111 == 0 {
		return fmt.Errorf("missing or invalid staged executable: %s", executable)
	}

	// Replacing a running app can leave its translocation mount busy and
	// cause Launch Services to reject the new app with fBsyErr (-47).
	if err := killOtherInstances(true); err != nil {
		return err
	}
	err = unix.RenamexNp(staged, destination, unix.RENAME_SWAP)
	if errors.Is(err, os.ErrNotExist) {
		// First install. Don't overwrite an app that appeared after the swap.
		err = unix.RenamexNp(staged, destination, unix.RENAME_EXCL)
	}
	// The authorization helper always targets /Applications/Ollama.app.
	if errors.Is(err, os.ErrPermission) && destination == updater.SystemWidePath {
		path := C.CString(staged)
		defer C.free(unsafe.Pointer(path))
		if C.moveToApplicationsWithAuthorization(path) {
			return nil
		}
	}
	return err
}

// appMoveSource identifies the original bundle that can safely go to Trash.
func appMoveSource(bundle string, running *unix.Stat_t, fs *unix.Statfs_t) (string, error) {
	source := bundle
	translocated := unix.ByteSliceToString(fs.Fstypename[:]) == "nullfs"
	if translocated {
		// App Translocation runs the app at <mount>/d/<name>. The mount
		// source is the path the user opened in Finder.
		var ok bool
		source, ok = updater.TranslocatedSource(bundle, fs)
		if !ok {
			return "", fmt.Errorf("unexpected app mount source %q", unix.ByteSliceToString(fs.Mntfromname[:]))
		}
	} else if fs.Flags&unix.MNT_RDONLY != 0 {
		// A disk image only needs to be copied.
		return "", nil
	}

	var original unix.Stat_t
	if err := unix.Lstat(source, &original); err != nil {
		return "", err
	}
	// nullfs preserves file IDs but assigns a different device ID.
	if original.Mode&unix.S_IFMT != unix.S_IFDIR || original.Ino != running.Ino ||
		(!translocated && original.Dev != running.Dev) {
		return "", fmt.Errorf("original app at %q no longer matches the running bundle", source)
	}
	return source, nil
}

type appProcessIdentity struct {
	pid       int
	startedAt int64
}

func (p appProcessIdentity) sameProcess(other appProcessIdentity) bool {
	return p.pid == other.pid && p.startedAt == other.startedAt
}

func (p appProcessIdentity) startedAfter(other appProcessIdentity) bool {
	if p.startedAt != other.startedAt {
		return p.startedAt > other.startedAt
	}
	return p.pid > other.pid
}

type appProcessStopMode uint8

const (
	appProcessStopForHandoff appProcessStopMode = iota
	appProcessStopGracefully
	appProcessStopForcefully
)

type appProcessController struct {
	discover func() ([]appProcessIdentity, error)
	running  func(appProcessIdentity) (bool, error)
	stop     func(appProcessIdentity, appProcessStopMode) error
}

type appSyncBarrierConfig struct {
	moving           bool
	handoffTimeout   time.Duration
	terminateTimeout time.Duration
	killTimeout      time.Duration
	pollInterval     time.Duration
	settlePeriod     time.Duration
}

// runAppSyncBarrier stops the other instances and waits for them to exit.
func runAppSyncBarrier(self appProcessIdentity, controller appProcessController, config appSyncBarrierConfig) error {
	started := time.Now()
	handoffDeadline := started.Add(config.handoffTimeout)
	terminateDeadline := handoffDeadline.Add(config.terminateTimeout)
	deadline := terminateDeadline.Add(config.killTimeout)
	sawEmpty := false

	for {
		processes, err := controller.discover()
		if err != nil {
			return err
		}
		// A confirmed Move takes precedence over a Dock launch of the old
		// version during the copy. Otherwise the newest launch wins.
		for _, process := range processes {
			if !config.moving && process.startedAfter(self) {
				return fmt.Errorf("%w: pid %d", errNewerAppInstance, process.pid)
			}
		}

		// Require two consecutive empty snapshots so a process that is still
		// appearing in NSWorkspace cannot slip through the barrier.
		if len(processes) == 0 {
			if sawEmpty {
				return nil
			}
			sawEmpty = true
			if !time.Now().Before(deadline) {
				return fmt.Errorf("timed out waiting for app instances to exit")
			}
			time.Sleep(config.settlePeriod)
			continue
		}
		sawEmpty = false

		for _, process := range processes {
			mode := appProcessStopForHandoff
			if config.moving && process.startedAfter(self) {
				// A competing launch is still in its own startup barrier and
				// has not installed its SIGUSR1 handler yet.
				mode = appProcessStopGracefully
			}
			if err := controller.stop(process, mode); err != nil {
				return err
			}
		}
		exited, err := waitForAppProcesses(processes, controller, handoffDeadline, config.pollInterval)
		if err != nil {
			return err
		}
		if !exited {
			for _, process := range processes {
				if err := controller.stop(process, appProcessStopGracefully); err != nil {
					return err
				}
			}
			exited, err = waitForAppProcesses(processes, controller, terminateDeadline, config.pollInterval)
			if err != nil {
				return err
			}
		}
		if !exited {
			// Graceful shutdown owns most of the deadline. Force only exact
			// surviving identities so one stuck instance cannot block update.
			for _, process := range processes {
				if err := controller.stop(process, appProcessStopForcefully); err != nil {
					return err
				}
			}
			exited, err = waitForAppProcesses(processes, controller, deadline, config.pollInterval)
			if err != nil {
				return err
			}
		}
		if !exited {
			return fmt.Errorf("timed out waiting for app instances to exit")
		}
	}
}

func waitForAppProcesses(processes []appProcessIdentity, controller appProcessController, deadline time.Time, pollInterval time.Duration) (bool, error) {
	for {
		running := false
		for _, process := range processes {
			alive, err := controller.running(process)
			if err != nil {
				return false, err
			}
			running = running || alive
		}
		if !running {
			return true, nil
		}
		if !time.Now().Before(deadline) {
			return false, nil
		}
		time.Sleep(pollInterval)
	}
}

const (
	appSyncBarrierHandoffTimeout   = 5 * time.Second
	appSyncBarrierTerminateTimeout = 30 * time.Second
	appSyncBarrierKillTimeout      = 5 * time.Second
	appSyncBarrierPollInterval     = 50 * time.Millisecond
	appSyncBarrierSettlePeriod     = 100 * time.Millisecond
)

var errNewerAppInstance = errors.New("newer app instance owns the handoff")

var killOtherInstances = runDarwinAppSyncBarrier

func darwinProcessIdentityForPID(pid int) (appProcessIdentity, error) {
	process, err := unix.SysctlKinfoProc("kern.proc.pid", pid)
	if err != nil {
		if errors.Is(err, unix.EIO) && errors.Is(syscall.Kill(pid, 0), syscall.ESRCH) {
			return appProcessIdentity{}, syscall.ESRCH
		}
		return appProcessIdentity{}, err
	}
	if int(process.Proc.P_pid) != pid {
		return appProcessIdentity{}, syscall.ESRCH
	}
	return appProcessIdentity{
		pid:       pid,
		startedAt: process.Proc.P_starttime.Sec*1_000_000 + int64(process.Proc.P_starttime.Usec),
	}, nil
}

func darwinOtherOllamaProcesses() ([]appProcessIdentity, error) {
	var discovered *C.AppProcessIdentity
	var count C.size_t
	if !C.otherOllamaProcesses(&discovered, &count) {
		return nil, errors.New("discover other Ollama app processes")
	}
	defer C.free(unsafe.Pointer(discovered))

	identities := unsafe.Slice(discovered, int(count))
	processes := make([]appProcessIdentity, len(identities))
	for i, process := range identities {
		processes[i] = appProcessIdentity{pid: int(process.pid), startedAt: int64(process.started_at)}
	}
	return processes, nil
}

func darwinAppProcessRunning(expected appProcessIdentity) (bool, error) {
	actual, err := darwinProcessIdentityForPID(expected.pid)
	if errors.Is(err, syscall.ESRCH) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("inspect Ollama app process %d: %w", expected.pid, err)
	}
	return actual.sameProcess(expected), nil
}

func stopDarwinAppProcess(process appProcessIdentity, mode appProcessStopMode) error {
	running, err := darwinAppProcessRunning(process)
	if err != nil || !running {
		return err
	}
	processSignal := syscall.SIGUSR1
	switch mode {
	case appProcessStopGracefully:
		processSignal = syscall.SIGTERM
	case appProcessStopForcefully:
		processSignal = syscall.SIGKILL
	}
	slog.Info("signaling Ollama app process", "pid", process.pid, "signal", processSignal)
	if err := syscall.Kill(process.pid, processSignal); err != nil && !errors.Is(err, syscall.ESRCH) {
		return fmt.Errorf("signal Ollama app process %d: %w", process.pid, err)
	}
	return nil
}

var darwinAppProcesses = appProcessController{
	discover: darwinOtherOllamaProcesses,
	running:  darwinAppProcessRunning,
	stop:     stopDarwinAppProcess,
}

func runDarwinAppSyncBarrier(moving bool) error {
	// NSWorkspace snapshots are not atomic, so two concurrent launches can both
	// pass if neither is visible yet. This edge case is intentionally unhandled.
	self, err := darwinProcessIdentityForPID(os.Getpid())
	if err == nil {
		err = runAppSyncBarrier(self, darwinAppProcesses, appSyncBarrierConfig{
			moving:           moving,
			handoffTimeout:   appSyncBarrierHandoffTimeout,
			terminateTimeout: appSyncBarrierTerminateTimeout,
			killTimeout:      appSyncBarrierKillTimeout,
			pollInterval:     appSyncBarrierPollInterval,
			settlePeriod:     appSyncBarrierSettlePeriod,
		})
	}
	switch {
	case errors.Is(err, errNewerAppInstance):
		slog.Info("newer Ollama app instance owns the handoff")
	case err != nil:
		slog.Warn("could not stop other Ollama instances", "error", err)
	}
	return err
}

func installSymlink() {
	if !isApp() {
		return
	}
	ollamaPath := filepath.Join(appUpdater.BundlePath(), "Contents", "Resources", "ollama")
	cliPath := C.CString(ollamaPath)
	defer C.free(unsafe.Pointer(cliPath))

	// Check the users path first
	cmd, _ := exec.LookPath("ollama")
	if cmd != "" {
		resolved, err := os.Readlink(cmd)
		if err == nil {
			tmp, err := filepath.Abs(resolved)
			if err == nil {
				resolved = tmp
			}
		} else {
			resolved = cmd
		}
		if resolved == ollamaPath {
			slog.Info("ollama already in users PATH", "cli", cmd)
			return
		}
	}

	code := C.installSymlink(cliPath)
	if code != 0 {
		slog.Error("Failed to install symlink")
	}
}

func UpdateAvailable(ver string) error {
	if isApp() {
		desktopUpdate.offer(ver)
	}
	return nil
}

func setNativeUpdate(state ui.UpdateState, _ string) {
	C.setUpdateAvailable(C.bool(state == ui.UpdateReady))
}

// macOS swaps the app without a progress window.
func updateProgressShown() {}

func showUpdateError(message string) {
	text := C.CString(message)
	defer C.free(unsafe.Pointer(text))
	C.showUpdateError(text)
}

var (
	handoffStopped  = make(chan struct{})
	stopHandoffOnce sync.Once
)

func osRun(startUpdates func(), startHidden bool, _ string) {
	handoffSignal := make(chan os.Signal, 1)
	handoffDone := make(chan struct{})
	signal.Notify(handoffSignal, syscall.SIGUSR1)
	defer signal.Stop(handoffSignal)
	defer close(handoffDone)
	go func() {
		select {
		case <-handoffSignal:
			slog.Info("received app handoff signal, shutting down")
			stopHandoffOnce.Do(func() { close(handoffStopped) })
			quit()
		case <-handoffDone:
			stopHandoffOnce.Do(func() { close(handoffStopped) })
		}
	}()

	if isApp() && !devMode {
		C.removeLegacyLoginItems()
	}
	go migrateClaude()
	startUpdates()

	// Run the native macOS app
	// Note: this will block until the app is closed
	slog.Debug("starting native darwin event loop")
	C.run(C._Bool(startHidden))
}

func quit() {
	C.quit()
}

// restartAfterUpdate closes the window and opens the new version, which takes
// over from this one. If it can't, this copy stays open.
func restartAfterUpdate(reopen string) (err error) {
	// Re-check before relaunching so closing, minimizing, or switching away
	// during extraction/authorization keeps the replacement in the background.
	if reopen != "" {
		reopen = windowForUpdate()
	}
	hideForRestart(true)
	defer func() {
		if err != nil {
			appUpdater.RelaunchFailed()
			hideForRestart(false)
		}
	}()
	appName := C.CString(appUpdater.BundlePath())
	defer C.free(unsafe.Pointer(appName))
	key, view := C.CString(updater.RestartWindowEnv), C.CString(reopen)
	defer C.free(unsafe.Pointer(key))
	defer C.free(unsafe.Pointer(view))
	pid := int(C.launchApp(appName, key, view))
	if pid <= 0 {
		return errors.New("could not launch the updated app")
	}
	launched, err := darwinProcessIdentityForPID(pid)
	if err != nil {
		return fmt.Errorf("updated app exited before taking over: %w", err)
	}
	return waitForReplacementHandoff(launched, darwinAppProcessRunning, stopDarwinAppProcess, handoffStopped, 15*time.Second, 100*time.Millisecond)
}

// Wait for the replacement app to send SIGUSR1. If it stalls past timeout,
// stop the replacement process before recovering the original UI so a delayed
// launch cannot unexpectedly terminate the recovered app later.
func waitForReplacementHandoff(
	launched appProcessIdentity,
	running func(appProcessIdentity) (bool, error),
	stop func(appProcessIdentity, appProcessStopMode) error,
	handoff <-chan struct{},
	timeout, poll time.Duration,
) error {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	ticker := time.NewTicker(poll)
	defer ticker.Stop()
	for {
		select {
		case <-handoff:
			return nil
		case <-timer.C:
			select {
			case <-handoff:
				return nil
			default:
			}
			stopStalledReplacement(launched, running, stop, poll)
			return errors.New("timed out waiting for the updated app to take over")
		case <-ticker.C:
			alive, err := running(launched)
			if err == nil && !alive {
				return errors.New("the updated app exited before taking over")
			}
		}
	}
}

func stopStalledReplacement(
	launched appProcessIdentity,
	running func(appProcessIdentity) (bool, error),
	stop func(appProcessIdentity, appProcessStopMode) error,
	poll time.Duration,
) {
	if stop == nil {
		return
	}
	controller := appProcessController{running: running}
	for _, step := range []struct {
		mode appProcessStopMode
		wait time.Duration
	}{
		{appProcessStopGracefully, 3 * time.Second},
		{appProcessStopForcefully, 2 * time.Second},
	} {
		if alive, err := running(launched); err == nil && !alive {
			return
		}
		if err := stop(launched, step.mode); err != nil {
			slog.Warn("could not stop stalled replacement app", "pid", launched.pid, "error", err)
		}
		if exited, _ := waitForAppProcesses([]appProcessIdentity{launched}, controller, time.Now().Add(step.wait), poll); exited {
			return
		}
	}
}

func openLicenses() error {
	path := filepath.Join(appUpdater.BundlePath(), "Contents", "Resources", licensesFile)
	return exec.Command("/usr/bin/open", path).Run()
}

// revealCommand shows a folder, or a file in its folder.
func revealCommand(path string, folder bool) *exec.Cmd {
	if folder {
		return exec.Command("open", "-a", "Finder", path)
	}
	return exec.Command("open", "-R", path)
}

type launchAgent struct{}

func systemLoginItem() ui.LoginItem {
	if !isApp() {
		return nil
	}
	return launchAgent{}
}

func (launchAgent) Status() (ui.LoginStatus, error) {
	status := C.loginItemStatus()
	return ui.LoginStatus{
		Enabled: status == C.SMAppServiceStatusEnabled,
		Locked:  status == C.SMAppServiceStatusRequiresApproval,
	}, nil
}

func (item launchAgent) SetEnabled(enabled bool) error {
	status, err := item.Status()
	if err != nil || status.Locked || status.Enabled == enabled {
		return err
	}
	if msg := C.setLoginItemEnabled(C.bool(enabled)); msg != nil {
		defer C.free(unsafe.Pointer(msg))
		return errors.New(C.GoString(msg))
	}
	return nil
}

func logStartup() {
	appPath := appUpdater.BundlePath()
	if appPath == updater.SystemWidePath {
		// Detect sandboxed scenario
		exe, err := os.Executable()
		if err == nil {
			p := filepath.Dir(exe)
			if filepath.Base(p) == "MacOS" {
				p = filepath.Dir(filepath.Dir(p))
				if p != appPath {
					slog.Info("starting sandboxed Ollama", "app", appPath, "sandbox", p)
					return
				}
			}
		}
	}
	slog.Info("starting Ollama", "app", appPath, "version", version.Version, "OS", updater.UserAgentOS())
}

func runInBackground() {
	cmd := exec.Command(filepath.Join(appUpdater.BundlePath(), "Contents", "MacOS", "Ollama"), "--login")
	// Unregistering the agent stops its process group. Keep the app running.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Run(); err != nil {
		slog.Error("failed to run Ollama", "bundlePath", appUpdater.BundlePath(), "error", err)
		os.Exit(1)
	}
}

//export handleConnectURL
func handleConnectURL() {
	handleConnectURLScheme()
}

// checkAndHandleExistingInstance is not needed on non-Windows platforms
func checkAndHandleExistingInstance(_ string) {}
