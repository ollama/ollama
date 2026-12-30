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
	"syscall"
	"time"
	"unsafe"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
	"github.com/ollama/ollama/app/version"
	"golang.org/x/sys/unix"
)

var ollamaPath = func() string {
	if updater.BundlePath != "" {
		return filepath.Join(updater.BundlePath, "Contents", "Resources", "ollama")
	}

	pwd, err := os.Getwd()
	if err != nil {
		slog.Warn("failed to get pwd", "error", err)
		return ""
	}
	return filepath.Join(pwd, "ollama")
}()

var (
	isApp      = updater.BundlePath != ""
	appLogPath = filepath.Join(os.Getenv("HOME"), ".ollama", "logs", "app.log")
)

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
	if err := updater.DoUpgrade(true); err != nil {
		slog.Error("upgrade failed", "error", err)
		return
	}
	slog.Debug("launching new version...")
	// TODO - consider a timer that aborts if this takes too long and we haven't been killed yet...
	LaunchNewApp()
	// not reached if upgrade works, the new app will kill this process
}

//export darwinStartHiddenTasks
func darwinStartHiddenTasks() {
	startHiddenTasks()
}

func init() {
	// Temporary code to mimic Squirrel ShipIt behavior
	if len(os.Args) > 2 {
		if os.Args[1] == "___launch___" {
			path := strings.TrimPrefix(os.Args[2], "file://")
			slog.Info("Ollama binary called as ShipIt - launching", "app", path)
			appName := C.CString(path)
			defer C.free(unsafe.Pointer(appName))
			C.launchApp(appName)
			slog.Info("other instance has been launched")
			time.Sleep(5 * time.Second)
			slog.Info("exiting with zero status")
			os.Exit(0)
		}
	}
}

// maybeMoveAndRestart checks if we should relocate
// and returns true if we did and should immediately exit
func maybeMoveAndRestart() appMove {
	if updater.BundlePath == "" {
		// Typically developer mode with 'go run ./cmd/app'
		return CannotMove
	}
	// Respect users intent if they chose "keep" vs. "replace" when dragging to Applications
	if strings.HasPrefix(updater.BundlePath, strings.TrimSuffix(updater.SystemWidePath, filepath.Ext(updater.SystemWidePath))) {
		return AlreadyMoved
	}

	// Ask to move to applications directory
	status := appMove(C.askToMoveToApplications())
	if status == MoveCompleted {
		// Double check
		if _, err := os.Stat(updater.SystemWidePath); err != nil {
			slog.Warn("stat failure after move", "path", updater.SystemWidePath, "error", err)
			return MoveError
		}
	}
	return status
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
	handoffTimeout   time.Duration
	terminateTimeout time.Duration
	killTimeout      time.Duration
	pollInterval     time.Duration
	settlePeriod     time.Duration
}

// runAppSyncBarrier elects the newest launch, stops every older instance, and
// returns only after no other instances remain.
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
		// Overlapping launches are ordered by process age. Only the newest
		// candidate may terminate existing instances.
		for _, process := range processes {
			if process.startedAfter(self) {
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
			if err := controller.stop(process, appProcessStopForHandoff); err != nil {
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

var (
	findOtherInstances = darwinOtherOllamaProcesses
	killOtherInstances = runDarwinAppSyncBarrier
)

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

func runDarwinAppSyncBarrier() bool {
	// NSWorkspace snapshots are not atomic, so two concurrent launches can both
	// pass if neither is visible yet. This edge case is intentionally unhandled.
	self, err := darwinProcessIdentityForPID(os.Getpid())
	if err == nil {
		err = runAppSyncBarrier(self, appProcessController{
			discover: findOtherInstances,
			running:  darwinAppProcessRunning,
			stop:     stopDarwinAppProcess,
		}, appSyncBarrierConfig{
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
		slog.Warn("app instance sync barrier failed, continuing startup", "error", err)
	}
	return continueAfterBarrierError(err)
}

// continueAfterBarrierError reports whether startup may proceed after the sync
// barrier. Losing the election to a newer instance is the only reason to block
// launch; any other failure leaves at most a stale instance running, so the
// app warns and continues rather than refusing to start.
func continueAfterBarrierError(err error) bool {
	return err == nil || !errors.Is(err, errNewerAppInstance)
}

// handleExistingInstance handles existing instances on macOS.
func handleExistingInstance(_, atLogin bool) bool {
	if !isApp {
		return true
	}
	if atLogin {
		// RunAtLoad can fire as soon as the person enables startup.
		// Never take over from the app that registered the agent.
		running, err := findOtherInstances()
		if err != nil {
			slog.Warn("unable to check for a running app at login", "error", err)
		}
		return len(running) == 0
	}
	return killOtherInstances()
}

func installSymlink() {
	if !isApp {
		return
	}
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
	slog.Debug("update detected, adjusting menu")
	// TODO (jmorganca): find a better check for development mode than checking the bundle path
	if updater.BundlePath != "" {
		C.updateAvailable()
		if page != nil {
			page.UpdateReady(ver)
		}
	}
	return nil
}

func osRun(_ func(), startHidden bool, _ string) {
	handoffSignal := make(chan os.Signal, 1)
	handoffDone := make(chan struct{})
	signal.Notify(handoffSignal, syscall.SIGUSR1)
	defer signal.Stop(handoffSignal)
	defer close(handoffDone)
	go func() {
		select {
		case <-handoffSignal:
			slog.Info("received app handoff signal, shutting down")
			quit()
		case <-handoffDone:
		}
	}()

	if isApp && !devMode {
		C.removeLegacyLoginItems()
	}
	go migrateClaude()

	// Run the native macOS app
	// Note: this will block until the app is closed
	slog.Debug("starting native darwin event loop")
	C.run(C._Bool(startHidden))
}

func quit() {
	C.quit()
}

func LaunchNewApp() {
	appName := C.CString(updater.BundlePath)
	defer C.free(unsafe.Pointer(appName))
	C.launchApp(appName)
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
	if !isApp {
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
	appPath := updater.BundlePath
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
	slog.Info("starting Ollama", "app", appPath, "version", version.Version, "OS", updater.UserAgentOS)
}

func runInBackground() {
	cmd := exec.Command(filepath.Join(updater.BundlePath, "Contents", "MacOS", "Ollama"), "--login")
	// Unregistering the agent stops its process group. Keep the app running.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Run(); err != nil {
		slog.Error("failed to run Ollama", "bundlePath", updater.BundlePath, "error", err)
		os.Exit(1)
	}
}

//export handleConnectURL
func handleConnectURL() {
	handleConnectURLScheme()
}

// checkAndHandleExistingInstance is not needed on non-Windows platforms
func checkAndHandleExistingInstance(_ string) {}

// installUpdate installs the downloaded update and starts the new version,
// as Restart to update in the menu does.
func installUpdate() {
	C.requestUpdate()
}
