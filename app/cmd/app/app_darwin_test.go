//go:build darwin

package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestInstallStagedApp(t *testing.T) {
	root := t.TempDir()
	staged := filepath.Join(root, "staging", "Ollama.app")
	installed := filepath.Join(root, "Ollama.app")
	executable := filepath.Join("Contents", "MacOS", "Ollama")
	for _, version := range []string{"first", "second"} {
		if err := os.MkdirAll(filepath.Join(staged, filepath.Dir(executable)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := installStagedApp(staged, installed); err == nil {
			t.Fatal("installed an incomplete bundle")
		}
		if err := os.WriteFile(filepath.Join(staged, executable), []byte(version), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := installStagedApp(staged, installed); err != nil {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(filepath.Join(installed, executable)); err != nil || string(got) != version {
			t.Fatalf("installed %q, %v, want %q", got, err, version)
		}
	}
	if got, err := os.ReadFile(filepath.Join(staged, executable)); err != nil || string(got) != "first" {
		t.Fatalf("expected the old app in staging after swap, got %q, %v", got, err)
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

func TestRunAppSyncBarrierDefersToNewerInstance(t *testing.T) {
	self := appProcessIdentity{pid: 10, startedAt: 10}
	newer := appProcessIdentity{pid: 20, startedAt: 20}
	stopped := false
	err := runAppSyncBarrier(self, appProcessController{
		discover: func() ([]appProcessIdentity, error) {
			return []appProcessIdentity{newer}, nil
		},
		running: func(appProcessIdentity) (bool, error) { return true, nil },
		stop: func(appProcessIdentity, appProcessStopMode) error {
			stopped = true
			return nil
		},
	}, appSyncBarrierConfig{killTimeout: time.Second})
	if !errors.Is(err, errNewerAppInstance) {
		t.Fatalf("barrier error = %v, want newer-instance error", err)
	}
	if stopped {
		t.Fatal("older launch stopped the newer instance")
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
	oldIsApp, oldKill := isApp, killOtherInstances
	t.Cleanup(func() {
		isApp, killOtherInstances = oldIsApp, oldKill
	})

	isApp = false
	killOtherInstances = func() error {
		t.Fatal("development build entered the packaged app handoff barrier")
		return nil
	}
	if !prepareLaunch(launchOptions{allowMove: true}) {
		t.Fatal("development build did not continue startup")
	}

	isApp = true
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
			killOtherInstances = func() error { return tt.err }
			if got := prepareLaunch(launchOptions{}); got != tt.want {
				t.Fatalf("prepareLaunch() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestLoginLaunchLeavesRunningAppAlone(t *testing.T) {
	oldIsApp, find, kill := isApp, findOtherInstances, killOtherInstances
	t.Cleanup(func() {
		isApp, findOtherInstances, killOtherInstances = oldIsApp, find, kill
	})
	isApp = true
	killOtherInstances = func() error {
		t.Fatal("login launch attempted to take over the running app")
		return nil
	}
	var running []appProcessIdentity
	findOtherInstances = func() ([]appProcessIdentity, error) { return running, nil }
	if !prepareLaunch(launchOptions{startHidden: true, atLogin: true}) {
		t.Fatal("login launch stopped with no running app")
	}
	running = []appProcessIdentity{{pid: 42}}
	if prepareLaunch(launchOptions{startHidden: true, atLogin: true}) {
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
