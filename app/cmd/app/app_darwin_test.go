//go:build darwin

package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"golang.org/x/sys/unix"
)

func TestDockLaunchDuringMove(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	if err := os.Mkdir(filepath.Join(home, ".ollama"), 0o700); err != nil {
		t.Fatal(err)
	}
	oldKill := killOtherInstances
	t.Cleanup(func() { killOtherInstances = oldKill })
	handoffs := 0
	killOtherInstances = func(moving bool) error {
		handoffs++
		return nil
	}

	lock, err := appMoveLock(true)
	if err != nil {
		t.Fatal(err)
	}
	if prepareMacLaunch("/Applications/Ollama.app", launchOptions{}) || handoffs != 0 {
		t.Fatal("Dock launch tried to stop the installer during the move")
	}
	if err := lock.Close(); err != nil {
		t.Fatal(err)
	}
	if !prepareMacLaunch("/Applications/Ollama.app", launchOptions{}) || handoffs != 1 {
		t.Fatal("installed app failed to start after the move")
	}
}

func TestLegacyHandoffDuringCopy(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		installed := appProcessIdentity{pid: 10, startedAt: 10}
		installer := appProcessIdentity{pid: 20, startedAt: 20}
		dock := appProcessIdentity{pid: 30, startedAt: 30}

		// The older release asks for a handoff before it appears in
		// NSWorkspace and will terminate the installer after five seconds.
		start := time.Now()
		handoff := make(chan os.Signal, 1)
		handoff <- syscall.SIGUSR1
		copied := make(chan string, 1)
		time.AfterFunc(6*time.Second, func() { copied <- "staged" })

		var stopped bool
		controller := appProcessController{
			discover: func() ([]appProcessIdentity, error) {
				if time.Since(start) < 250*time.Millisecond {
					return []appProcessIdentity{installed}, nil
				}
				return []appProcessIdentity{installed, dock}, nil
			},
			stop: func(process appProcessIdentity, mode appProcessStopMode) error {
				if process != dock || mode != appProcessStopGracefully || stopped {
					t.Fatalf("unexpected stop during copy: %+v, mode %v", process, mode)
				}
				if time.Since(start) >= 5*time.Second {
					t.Fatal("competing launch reached its termination deadline")
				}
				stopped = true
				return nil
			},
		}
		if got := waitForAppCopy(installer, controller, copied, handoff); got != "staged" || !stopped {
			t.Fatalf("staged = %q, stopped competing launch = %t", got, stopped)
		}
	})
}

func TestInstallStagedApp(t *testing.T) {
	oldKill := killOtherInstances
	t.Cleanup(func() { killOtherInstances = oldKill })
	for _, tt := range []struct {
		name                    string
		first, incomplete, busy bool
	}{
		{name: "first install", first: true},
		{name: "replace"},
		{name: "incomplete", incomplete: true},
		{name: "busy", busy: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			root := t.TempDir()
			temp := filepath.Join(root, "TemporaryItems")
			staged := filepath.Join(temp, "staging", "Ollama.app")
			installed := filepath.Join(root, "Ollama.app")
			executable := filepath.Join("Contents", "MacOS", "Ollama")
			writeApp := func(bundle, version string) {
				t.Helper()
				path := filepath.Join(bundle, executable)
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte(version), 0o755); err != nil {
					t.Fatal(err)
				}
			}
			if !tt.first {
				writeApp(installed, "old")
			}
			writeApp(staged, "new")
			if tt.incomplete {
				if err := os.Remove(filepath.Join(staged, executable)); err != nil {
					t.Fatal(err)
				}
			}

			// macOS allows access to the replacement directory but can
			// prevent listing its parent.
			if err := os.Chmod(temp, 0o300); err != nil {
				t.Fatal(err)
			}
			defer os.Chmod(temp, 0o700)
			killOtherInstances = func(moving bool) error {
				if !moving || tt.incomplete {
					t.Fatal("unexpected handoff")
				}
				if tt.busy {
					return errors.New("app still running")
				}
				return nil
			}
			err := installStagedApp(staged, installed)
			want := "new"
			if tt.busy || tt.incomplete {
				want = "old"
				if err == nil {
					t.Fatal("expected install to fail")
				}
			} else if err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(filepath.Dir(staged)); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("staging directory left behind: %v", err)
			}
			if got, err := os.ReadFile(filepath.Join(installed, executable)); err != nil || string(got) != want {
				t.Fatalf("installed %q, %v, want %q", got, err, want)
			}
		})
	}
}

func TestAppMoveSource(t *testing.T) {
	root := t.TempDir()
	downloads := filepath.Join(root, "Downloads")
	source := filepath.Join(downloads, "Ollama 2.app")
	if err := os.MkdirAll(source, 0o755); err != nil {
		t.Fatal(err)
	}

	var running unix.Stat_t
	if err := unix.Lstat(source, &running); err != nil {
		t.Fatal(err)
	}
	if got, err := appMoveSource(source, &running, &unix.Statfs_t{}); err != nil || got != source {
		t.Fatalf("local source = %q, %v, want %q", got, err, source)
	}
	fs := unix.Statfs_t{Flags: unix.MNT_RDONLY}
	if got, err := appMoveSource(source, &running, &fs); err != nil || got != "" {
		t.Fatalf("read-only disk image: got %q, %v", got, err)
	}

	// A translocated app has the original file ID on a different device.
	mount := filepath.Join(root, "AppTranslocation", "uuid")
	bundle := filepath.Join(mount, "d", filepath.Base(source))
	translocated := running
	translocated.Dev++
	copy(fs.Fstypename[:], "nullfs")
	copy(fs.Mntonname[:], mount)
	copy(fs.Mntfromname[:], source)
	if got, err := appMoveSource(bundle, &translocated, &fs); err != nil || got != source {
		t.Fatalf("translocated source = %q, %v, want %q", got, err, source)
	}
	if got, err := appMoveSource(source, &translocated, &fs); err == nil || got != "" {
		t.Fatalf("accepted a bundle outside the translocation mount: %q", got)
	}

	// The original path may have been replaced while the prompt was open.
	if err := os.Rename(source, filepath.Join(downloads, "Old.app")); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(source, 0o755); err != nil {
		t.Fatal(err)
	}
	if got, err := appMoveSource(bundle, &translocated, &fs); err == nil || got != "" {
		t.Fatalf("would trash a different app at translocation source %q", got)
	}
	if got, err := appMoveSource(source, &running, &unix.Statfs_t{}); err == nil || got != "" {
		t.Fatalf("would trash a different app at %q", got)
	}
}

func TestRunAppSyncBarrierStopsOlderInstances(t *testing.T) {
	for _, test := range []struct {
		name      string
		exitOn    appProcessStopMode
		wantStops []appProcessStopMode
	}{
		{name: "handoff", exitOn: appProcessStopForHandoff, wantStops: []appProcessStopMode{appProcessStopForHandoff}},
		{name: "graceful", exitOn: appProcessStopGracefully, wantStops: []appProcessStopMode{appProcessStopForHandoff, appProcessStopGracefully}},
		{name: "forced", exitOn: appProcessStopForcefully, wantStops: []appProcessStopMode{appProcessStopForHandoff, appProcessStopGracefully, appProcessStopForcefully}},
	} {
		t.Run(test.name, func(t *testing.T) {
			self := appProcessIdentity{pid: 20, startedAt: 20}
			older := appProcessIdentity{pid: 10, startedAt: 10}
			alive := true
			var stops []appProcessStopMode
			controller := appProcessController{
				discover: func() ([]appProcessIdentity, error) {
					if alive {
						return []appProcessIdentity{older}, nil
					}
					return nil, nil
				},
				running: func(process appProcessIdentity) (bool, error) {
					return alive && process.sameProcess(older), nil
				},
				stop: func(process appProcessIdentity, mode appProcessStopMode) error {
					if !process.sameProcess(older) {
						t.Fatalf("stopped process %+v, want %+v", process, older)
					}
					stops = append(stops, mode)
					if mode == test.exitOn {
						alive = false
					}
					return nil
				},
			}

			err := runAppSyncBarrier(self, controller, appSyncBarrierConfig{
				killTimeout:  time.Second,
				pollInterval: time.Millisecond,
			})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(stops, test.wantStops) {
				t.Fatalf("stop modes = %v, want %v", stops, test.wantStops)
			}
		})
	}
}

func TestRunAppSyncBarrierStopsEveryOlderInstance(t *testing.T) {
	self := appProcessIdentity{pid: 30, startedAt: 30}
	graceful := appProcessIdentity{pid: 10, startedAt: 10}
	stubborn := appProcessIdentity{pid: 20, startedAt: 20}
	late := appProcessIdentity{pid: 25, startedAt: 25}
	alive := map[appProcessIdentity]bool{
		graceful: true,
		stubborn: true,
	}
	type stoppedProcess struct {
		process appProcessIdentity
		mode    appProcessStopMode
	}
	var stops []stoppedProcess
	lateDiscovered := false
	controller := appProcessController{
		discover: func() ([]appProcessIdentity, error) {
			if !alive[graceful] && !alive[stubborn] && !lateDiscovered {
				alive[late] = true
				lateDiscovered = true
			}
			var processes []appProcessIdentity
			for _, process := range []appProcessIdentity{graceful, stubborn, late} {
				if alive[process] {
					processes = append(processes, process)
				}
			}
			return processes, nil
		},
		running: func(process appProcessIdentity) (bool, error) {
			return alive[process], nil
		},
		stop: func(process appProcessIdentity, mode appProcessStopMode) error {
			if !alive[process] {
				return nil
			}
			stops = append(stops, stoppedProcess{process: process, mode: mode})
			if !process.sameProcess(stubborn) || mode == appProcessStopForcefully {
				alive[process] = false
			}
			return nil
		},
	}

	err := runAppSyncBarrier(self, controller, appSyncBarrierConfig{
		killTimeout:  time.Second,
		pollInterval: time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []stoppedProcess{
		{process: graceful, mode: appProcessStopForHandoff},
		{process: stubborn, mode: appProcessStopForHandoff},
		{process: stubborn, mode: appProcessStopGracefully},
		{process: stubborn, mode: appProcessStopForcefully},
		{process: late, mode: appProcessStopForHandoff},
	}
	if !slices.Equal(stops, want) {
		t.Fatalf("stops = %+v, want %+v", stops, want)
	}
}

func TestRunAppSyncBarrierNewerLaunch(t *testing.T) {
	self := appProcessIdentity{pid: 10, startedAt: 10}
	newer := appProcessIdentity{pid: 20, startedAt: 20}
	running := true
	controller := appProcessController{
		discover: func() ([]appProcessIdentity, error) {
			if running {
				return []appProcessIdentity{newer}, nil
			}
			return nil, nil
		},
		running: func(appProcessIdentity) (bool, error) { return running, nil },
		stop: func(process appProcessIdentity, mode appProcessStopMode) error {
			if process != newer || mode != appProcessStopGracefully {
				t.Fatalf("unexpected stop: %+v, mode %v", process, mode)
			}
			running = false
			return nil
		},
	}
	config := appSyncBarrierConfig{killTimeout: time.Second}
	if err := runAppSyncBarrier(self, controller, config); !errors.Is(err, errNewerAppInstance) || !running {
		t.Fatalf("normal launch should yield to newer process, got %v, running=%v", err, running)
	}

	// A user clicked the installed app in the Dock while Move was copying.
	config.moving = true
	if err := runAppSyncBarrier(self, controller, config); err != nil || running {
		t.Fatalf("move should stop newer process, got %v, running=%v", err, running)
	}
}

func TestRunAppSyncBarrierRequiresSettledEmptyList(t *testing.T) {
	queries := 0
	err := runAppSyncBarrier(appProcessIdentity{pid: 1, startedAt: 1}, appProcessController{
		discover: func() ([]appProcessIdentity, error) {
			queries++
			return nil, nil
		},
	}, appSyncBarrierConfig{killTimeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if queries != 2 {
		t.Fatalf("discovery queries = %d, want 2", queries)
	}
}

func TestPrepareLaunch(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	oldKill := killOtherInstances
	t.Cleanup(func() {
		killOtherInstances = oldKill
	})

	killOtherInstances = func(bool) error {
		t.Fatal("development build entered the packaged app handoff barrier")
		return nil
	}
	if !prepareMacLaunch("", launchOptions{allowMove: true}) {
		t.Fatal("development build did not continue startup")
	}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{name: "success", err: nil, want: true},
		{name: "discovery failure", err: errors.New("discover other Ollama app processes"), want: true},
		{name: "handoff timeout", err: errors.New("timed out waiting for app instances to exit"), want: true},
		{name: "newer instance", err: fmt.Errorf("%w: pid 2", errNewerAppInstance), want: false},
		{name: "wrapped newer instance", err: fmt.Errorf("barrier: %w", fmt.Errorf("%w: pid 2", errNewerAppInstance)), want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			killOtherInstances = func(moving bool) error {
				if moving {
					t.Fatal("normal launch claimed move priority")
				}
				return tt.err
			}
			if got := prepareMacLaunch("/Applications/Ollama.app", launchOptions{}); got != tt.want {
				t.Fatalf("prepareMacLaunch() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestLoginLaunchLeavesRunningAppAlone(t *testing.T) {
	find, kill := darwinAppProcesses.discover, killOtherInstances
	t.Cleanup(func() {
		darwinAppProcesses.discover, killOtherInstances = find, kill
	})
	killOtherInstances = func(bool) error {
		t.Fatal("login launch attempted to take over the running app")
		return nil
	}
	var running []appProcessIdentity
	darwinAppProcesses.discover = func() ([]appProcessIdentity, error) { return running, nil }
	if !prepareMacLaunch("/Applications/Ollama.app", launchOptions{startHidden: true, atLogin: true}) {
		t.Fatal("login launch stopped with no running app")
	}
	running = []appProcessIdentity{{pid: 42}}
	if prepareMacLaunch("/Applications/Ollama.app", launchOptions{startHidden: true, atLogin: true}) {
		t.Fatal("login launch continued with an app already running")
	}
}

func TestDarwinAppProcessRunningReportsExitedProcess(t *testing.T) {
	running, err := darwinAppProcessRunning(appProcessIdentity{pid: 1 << 30, startedAt: 1})
	if err != nil {
		t.Fatal(err)
	}
	if running {
		t.Fatal("nonexistent process reported as running")
	}
}

func TestWaitForReplacementHandoff(t *testing.T) {
	launched := appProcessIdentity{pid: 42, startedAt: 100}
	noStop := func(appProcessIdentity, appProcessStopMode) error {
		t.Fatal("unexpected stop call")
		return nil
	}
	t.Run("handoff received", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			handoff := make(chan struct{})
			done := make(chan error, 1)
			go func() {
				done <- waitForReplacementHandoff(launched, func(appProcessIdentity) (bool, error) { return true, nil }, noStop, handoff, 15*time.Second, 100*time.Millisecond)
			}()
			time.Sleep(200 * time.Millisecond)
			close(handoff)
			if err := <-done; err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	})
	t.Run("early exit", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			polls := 0
			err := waitForReplacementHandoff(launched, func(appProcessIdentity) (bool, error) {
				polls++
				return polls < 2, nil
			}, noStop, make(chan struct{}), 15*time.Second, 100*time.Millisecond)
			if err == nil {
				t.Fatal("expected error when replacement exits early")
			}
		})
	})
	t.Run("timeout stops gracefully", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			alive := true
			var stops []appProcessStopMode
			err := waitForReplacementHandoff(launched, func(appProcessIdentity) (bool, error) {
				return alive, nil
			}, func(p appProcessIdentity, mode appProcessStopMode) error {
				if p != launched {
					t.Fatalf("stopped unexpected process: %+v", p)
				}
				stops = append(stops, mode)
				if mode == appProcessStopGracefully {
					alive = false
				}
				return nil
			}, make(chan struct{}), time.Second, 100*time.Millisecond)
			if err == nil {
				t.Fatal("expected timeout error when replacement never hands off")
			}
			if !slices.Equal(stops, []appProcessStopMode{appProcessStopGracefully}) || alive {
				t.Fatalf("stops=%v alive=%v, want graceful stop only", stops, alive)
			}
		})
	})
	t.Run("timeout escalates to force kill", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			alive := true
			var stops []appProcessStopMode
			err := waitForReplacementHandoff(launched, func(appProcessIdentity) (bool, error) {
				return alive, nil
			}, func(p appProcessIdentity, mode appProcessStopMode) error {
				stops = append(stops, mode)
				if mode == appProcessStopForcefully {
					alive = false
				}
				return nil
			}, make(chan struct{}), time.Second, 100*time.Millisecond)
			if err == nil {
				t.Fatal("expected timeout error when replacement never hands off")
			}
			want := []appProcessStopMode{appProcessStopGracefully, appProcessStopForcefully}
			if !slices.Equal(stops, want) || alive {
				t.Fatalf("stops=%v alive=%v, want %v", stops, alive, want)
			}
		})
	})
}
