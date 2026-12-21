package cmd

import (
	"bytes"
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/cmd/config"
	"github.com/ollama/ollama/cmd/launch"
	"github.com/ollama/ollama/cmd/tui"
)

func TestRootCommandHelpAndLauncher(t *testing.T) {
	stdin, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	oldStdin, oldInteractive := os.Stdin, isInteractiveTerminal
	os.Stdin = stdin
	t.Cleanup(func() {
		os.Stdin, isInteractiveTerminal = oldStdin, oldInteractive
		stdin.Close()
	})

	for _, tt := range []struct {
		name        string
		interactive bool
		args        []string
		wantHelp    bool
	}{
		{name: "noninteractive bare command", args: []string{}, wantHelp: true},
		{name: "interactive bare command", interactive: true, args: []string{}},
		{name: "interactive explicit help", interactive: true, args: []string{"--help"}, wantHelp: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			home := t.TempDir()
			setCmdTestHome(t, home)
			isInteractiveTerminal = func() bool { return tt.interactive }

			var requests atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				http.Error(w, "launcher heartbeat", http.StatusServiceUnavailable)
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)

			var output bytes.Buffer
			root := NewCLI()
			root.SetArgs(tt.args)
			root.SetOut(&output)
			stderr := captureOutput(t, &os.Stderr, func() {
				if err := root.Execute(); err != nil {
					t.Errorf("Execute() = %v", err)
				}
			})

			if tt.wantHelp {
				for _, text := range []string{"Large language model runner", "Usage:", "Available Commands:"} {
					if !strings.Contains(output.String(), text) {
						t.Errorf("help missing %q: %s", text, output.String())
					}
				}
				if stderr != "" {
					t.Errorf("unexpected stderr: %s", stderr)
				}
				if got := requests.Load(); got != 0 {
					t.Errorf("help made %d server requests", got)
				}
				entries, err := os.ReadDir(home)
				if err != nil {
					t.Fatal(err)
				}
				if len(entries) != 0 {
					t.Errorf("help wrote to home: %v", entries)
				}
			} else {
				if output.Len() != 0 {
					t.Errorf("interactive command printed help: %s", output.String())
				}
				if got := requests.Load(); got != 1 {
					t.Errorf("launcher made %d heartbeat requests, want 1", got)
				}
			}
		})
	}
}

func TestLaunchConnectionDropShowsHelpfulError(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			conn.Close()
		}
	}()
	t.Setenv("OLLAMA_HOST", "http://"+ln.Addr().String())

	root := NewCLI()
	root.SetArgs([]string{"launch", "claude"})
	err = root.Execute()
	if err == nil {
		t.Fatal("expected launch to report connection failure")
	}
	for _, want := range []string{"Ollama is running", "OLLAMA_HOST"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("launch error %q does not mention %q", err, want)
		}
	}
	if strings.Contains(err.Error(), "EOF") {
		t.Errorf("launch error leaks raw transport failure: %v", err)
	}
}

func setCmdTestHome(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
}

func unexpectedRunModelResolution(t *testing.T) func(context.Context, launch.RunModelRequest) (string, error) {
	t.Helper()
	return func(ctx context.Context, req launch.RunModelRequest) (string, error) {
		t.Fatalf("did not expect run-model resolution: %+v", req)
		return "", nil
	}
}

func unexpectedIntegrationLaunch(t *testing.T) func(context.Context, launch.IntegrationLaunchRequest) error {
	t.Helper()
	return func(ctx context.Context, req launch.IntegrationLaunchRequest) error {
		t.Fatalf("did not expect integration launch: %+v", req)
		return nil
	}
}

func unexpectedModelLaunch(t *testing.T) func(*cobra.Command, string) error {
	t.Helper()
	return func(cmd *cobra.Command, model string) error {
		t.Fatalf("did not expect chat launch: %s", model)
		return nil
	}
}

func TestRunInteractiveTUI_RunModelActionsUseResolveRunModel(t *testing.T) {
	tests := []struct {
		name      string
		action    tui.TUIAction
		wantForce bool
		wantModel string
	}{
		{
			name:      "enter uses saved model flow",
			action:    tui.TUIAction{Kind: tui.TUIActionRunModel},
			wantModel: "qwen3:8b",
		},
		{
			name:      "right forces picker",
			action:    tui.TUIAction{Kind: tui.TUIActionRunModel, ForceConfigure: true},
			wantForce: true,
			wantModel: "glm-5:cloud",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setCmdTestHome(t, t.TempDir())

			var menuCalls int
			runMenu := func(state *launch.LauncherState) (tui.TUIAction, error) {
				menuCalls++
				if menuCalls == 1 {
					return tt.action, nil
				}
				return tui.TUIAction{Kind: tui.TUIActionNone}, nil
			}

			var gotReq launch.RunModelRequest
			var launched string
			prefetchedAccount := &launch.AccountState{}
			accountUpdates := func(context.Context) <-chan *launch.AccountState { return nil }
			deps := launcherDeps{
				buildState: func(ctx context.Context) (*launch.LauncherState, error) {
					return &launch.LauncherState{}, nil
				},
				runMenu: func(state *launch.LauncherState) (tui.TUIAction, error) {
					if state.AccountState != prefetchedAccount {
						t.Fatalf("prefetched account state was not piped to menu state")
					}
					return runMenu(state)
				},
				resolveRunModel: func(ctx context.Context, req launch.RunModelRequest) (string, error) {
					gotReq = req
					return tt.wantModel, nil
				},
				launchIntegration: unexpectedIntegrationLaunch(t),
				runModel: func(cmd *cobra.Command, model string) error {
					launched = model
					return nil
				},
				accountState: func() *launch.AccountState {
					return prefetchedAccount
				},
				accountStateUpdates: accountUpdates,
			}

			cmd := &cobra.Command{}
			cmd.SetContext(context.Background())
			for {
				continueLoop, err := runInteractiveTUIStep(cmd, deps)
				if err != nil {
					t.Fatalf("unexpected step error: %v", err)
				}
				if !continueLoop {
					break
				}
			}

			if gotReq.ForcePicker != tt.wantForce {
				t.Fatalf("expected ForcePicker=%v, got %v", tt.wantForce, gotReq.ForcePicker)
			}
			if gotReq.AccountState != prefetchedAccount {
				t.Fatalf("expected prefetched account state to be passed to run model request")
			}
			if gotReq.AccountStateUpdates == nil {
				t.Fatalf("expected account state updates to be passed to run model request")
			}
			if launched != tt.wantModel {
				t.Fatalf("expected interactive launcher to run %q, got %q", tt.wantModel, launched)
			}
			if got := config.LastSelection(); got != "run" {
				t.Fatalf("expected last selection to be run, got %q", got)
			}
		})
	}
}

func TestRunInteractiveTUI_IntegrationActionsUseLaunchIntegration(t *testing.T) {
	tests := []struct {
		name      string
		action    tui.TUIAction
		wantForce bool
	}{
		{
			name:   "enter launches integration",
			action: tui.TUIAction{Kind: tui.TUIActionLaunchIntegration, Integration: "claude"},
		},
		{
			name:      "right forces configure",
			action:    tui.TUIAction{Kind: tui.TUIActionLaunchIntegration, Integration: "claude", ForceConfigure: true},
			wantForce: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setCmdTestHome(t, t.TempDir())

			var menuCalls int
			runMenu := func(state *launch.LauncherState) (tui.TUIAction, error) {
				menuCalls++
				if menuCalls == 1 {
					return tt.action, nil
				}
				return tui.TUIAction{Kind: tui.TUIActionNone}, nil
			}

			var gotReq launch.IntegrationLaunchRequest
			prefetchedAccount := &launch.AccountState{}
			accountUpdates := func(context.Context) <-chan *launch.AccountState { return nil }
			deps := launcherDeps{
				buildState: func(ctx context.Context) (*launch.LauncherState, error) {
					return &launch.LauncherState{}, nil
				},
				runMenu: func(state *launch.LauncherState) (tui.TUIAction, error) {
					if state.AccountState != prefetchedAccount {
						t.Fatalf("prefetched account state was not piped to menu state")
					}
					return runMenu(state)
				},
				resolveRunModel: unexpectedRunModelResolution(t),
				launchIntegration: func(ctx context.Context, req launch.IntegrationLaunchRequest) error {
					gotReq = req
					return nil
				},
				runModel: unexpectedModelLaunch(t),
				accountState: func() *launch.AccountState {
					return prefetchedAccount
				},
				accountStateUpdates: accountUpdates,
			}

			cmd := &cobra.Command{}
			cmd.SetContext(context.Background())
			for {
				continueLoop, err := runInteractiveTUIStep(cmd, deps)
				if err != nil {
					t.Fatalf("unexpected step error: %v", err)
				}
				if !continueLoop {
					break
				}
			}

			if gotReq.Name != "claude" {
				t.Fatalf("expected integration name to be passed through, got %q", gotReq.Name)
			}
			if gotReq.ForceConfigure != tt.wantForce {
				t.Fatalf("expected ForceConfigure=%v, got %v", tt.wantForce, gotReq.ForceConfigure)
			}
			if gotReq.AccountState != prefetchedAccount {
				t.Fatalf("expected prefetched account state to be passed to integration request")
			}
			if gotReq.AccountStateUpdates == nil {
				t.Fatalf("expected account state updates to be passed to integration request")
			}
			if got := config.LastSelection(); got != "claude" {
				t.Fatalf("expected last selection to be claude, got %q", got)
			}
		})
	}
}

func TestRunLauncherAction_RunModelContinuesAfterCancellation(t *testing.T) {
	setCmdTestHome(t, t.TempDir())

	cmd := &cobra.Command{}
	cmd.SetContext(context.Background())

	continueLoop, err := runLauncherAction(cmd, tui.TUIAction{Kind: tui.TUIActionRunModel}, launcherDeps{
		buildState: nil,
		runMenu:    nil,
		resolveRunModel: func(ctx context.Context, req launch.RunModelRequest) (string, error) {
			return "", launch.ErrCancelled
		},
		launchIntegration: unexpectedIntegrationLaunch(t),
		runModel:          unexpectedModelLaunch(t),
	})
	if err != nil {
		t.Fatalf("expected nil error on cancellation, got %v", err)
	}
	if !continueLoop {
		t.Fatal("expected cancellation to continue the menu loop")
	}
}

func TestRunLauncherAction_GUIAppsExitTUILoop(t *testing.T) {
	setCmdTestHome(t, t.TempDir())

	cmd := &cobra.Command{}
	cmd.SetContext(context.Background())

	for _, integration := range []string{"chatgpt", "vscode"} {
		continueLoop, err := runLauncherAction(cmd, tui.TUIAction{Kind: tui.TUIActionLaunchIntegration, Integration: integration}, launcherDeps{
			resolveRunModel: unexpectedRunModelResolution(t),
			launchIntegration: func(ctx context.Context, req launch.IntegrationLaunchRequest) error {
				return nil
			},
			runModel: unexpectedModelLaunch(t),
		})
		if err != nil {
			t.Fatalf("expected nil error for %s, got %v", integration, err)
		}
		if continueLoop {
			t.Fatalf("expected %s launch to exit the TUI loop (return false)", integration)
		}
	}

	// Other integrations should continue the TUI loop (return true).
	continueLoop, err := runLauncherAction(cmd, tui.TUIAction{Kind: tui.TUIActionLaunchIntegration, Integration: "claude"}, launcherDeps{
		resolveRunModel: unexpectedRunModelResolution(t),
		launchIntegration: func(ctx context.Context, req launch.IntegrationLaunchRequest) error {
			return nil
		},
		runModel: unexpectedModelLaunch(t),
	})
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	if !continueLoop {
		t.Fatal("expected non-vscode integration to continue the TUI loop (return true)")
	}
}

func TestRunLauncherAction_IntegrationContinuesAfterCancellation(t *testing.T) {
	setCmdTestHome(t, t.TempDir())

	cmd := &cobra.Command{}
	cmd.SetContext(context.Background())

	continueLoop, err := runLauncherAction(cmd, tui.TUIAction{Kind: tui.TUIActionLaunchIntegration, Integration: "claude"}, launcherDeps{
		buildState:      nil,
		runMenu:         nil,
		resolveRunModel: unexpectedRunModelResolution(t),
		launchIntegration: func(ctx context.Context, req launch.IntegrationLaunchRequest) error {
			return launch.ErrCancelled
		},
		runModel: unexpectedModelLaunch(t),
	})
	if err != nil {
		t.Fatalf("expected nil error on cancellation, got %v", err)
	}
	if !continueLoop {
		t.Fatal("expected cancellation to continue the menu loop")
	}
}
