package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/agent"
)

func TestACPTerminalCreation(t *testing.T) {
	for _, mode := range []string{"slow approval", "cancel", "timeout", "client error", "kill rejected", "release retry", "cleanup failed"} {
		t.Run(mode, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var out bytes.Buffer
				server := &acpServer{out: json.NewEncoder(&out), pending: make(map[string]acpPending)}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				turn := &acpTurn{
					server: server, session: &acpSession{id: "session"}, cancel: cancel,
					calls: map[string]*acpCall{"call": {id: "wire"}},
				}
				next := func(method string) acpMessage {
					t.Helper()
					synctest.Wait()
					server.outMu.Lock()
					line, err := out.ReadBytes('\n')
					server.outMu.Unlock()
					if err != nil {
						t.Fatalf("missing %s: %v", method, err)
					}
					var msg acpMessage
					if err := json.Unmarshal(line, &msg); err != nil || msg.Method != method {
						t.Fatalf("want %s, got %+v (%v)", method, msg, err)
					}
					return msg
				}
				respond := func(msg acpMessage, result string) {
					server.resolveRequest(acpMessage{ID: msg.ID, Result: json.RawMessage(result)})
				}
				command, stop := context.WithTimeout(ctx, time.Minute)
				defer stop()
				done := make(chan error, 1)
				go func() {
					_, err := turn.terminal(command, agent.ToolContext{ToolCallID: "call"}, []string{"bash", "-c", "echo ok"})
					done <- err
				}()
				create := next("terminal/create")
				switch mode {
				case "slow approval":
					time.Sleep(10 * time.Second)
					respond(create, `{"terminalId":"one"}`)
					next("session/update")
					respond(next("terminal/wait_for_exit"), `{"exitCode":0}`)
					respond(next("terminal/output"), `{"output":"ok"}`)
					respond(next("terminal/release"), `{}`)
					if err := <-done; err != nil {
						t.Fatal(err)
					}
				case "cancel", "timeout":
					if mode == "cancel" {
						cancel()
					} else {
						time.Sleep(time.Minute)
					}
					notification := next("$/cancel_request")
					if !bytes.Contains(notification.Params, create.ID) {
						t.Fatalf("cancelled wrong request: %s", notification.Params)
					}
					if err := <-done; err != command.Err() {
						t.Fatalf("got %v, want %v", err, command.Err())
					}
					if ctx.Err() == nil {
						t.Fatal("turn can retry a command with unknown launch status")
					}
					time.Sleep(10 * time.Second)
					respond(create, `{"terminalId":"late"}`)
					for _, method := range []string{"terminal/kill", "terminal/release"} {
						msg := next(method)
						if !bytes.Contains(msg.Params, []byte(`"terminalId":"late"`)) {
							t.Fatalf("wrong terminal: %s", msg.Params)
						}
						respond(msg, `{}`)
					}
				case "client error":
					server.resolveRequest(acpMessage{ID: create.ID, Error: json.RawMessage(`{"message":"refused"}`)})
					if err := <-done; err == nil || !strings.Contains(err.Error(), "refused") {
						t.Fatalf("terminal/create: %v", err)
					}
				case "kill rejected", "release retry", "cleanup failed":
					reject := func(method string) {
						server.resolveRequest(acpMessage{ID: next(method).ID, Error: json.RawMessage(`{"message":"refused"}`)})
					}
					respond(create, `{"terminalId":"running"}`)
					next("session/update")
					reject("terminal/wait_for_exit")
					reject("terminal/kill")
					if mode != "kill rejected" {
						msg := next("terminal/release")
						time.Sleep(time.Second + time.Millisecond)
						respond(msg, `{}`)
					}
					if mode == "cleanup failed" {
						reject("terminal/release")
					} else {
						respond(next("terminal/release"), `{}`)
					}
					if err := <-done; err == nil || !strings.Contains(err.Error(), "terminal/wait_for_exit") {
						t.Fatalf("lost original failure: %v", err)
					}
					if (ctx.Err() != nil) != (mode == "cleanup failed") {
						t.Fatalf("unexpected turn cancellation: %v", ctx.Err())
					}
				}
				synctest.Wait()
				if out.Len() != 0 || len(server.pending) != 0 {
					t.Fatalf("unexpected messages %s, pending %d", out.Bytes(), len(server.pending))
				}
			})
		})
	}
}

func TestACPFlags(t *testing.T) {
	for flag, want := range map[string]string{"--auto": "auto", "--yolo": "full", "--permission-mode=ask": "ask", "--review-model=judge": "auto"} {
		run, _, err := NewCLI().Find([]string{"run"})
		if err != nil {
			t.Fatal(err)
		}
		if err := run.ParseFlags([]string{"-x", "model", "--acp", flag}); err != nil {
			t.Fatal(err)
		}
		if err := run.ValidateArgs(run.Flags().Args()); err != nil {
			t.Errorf("%s: %v", flag, err)
		}
		if got := runPermissionMode(run, true); got != want {
			t.Errorf("%s: mode = %q, want %q", flag, got, want)
		}
	}
	for _, args := range [][]string{
		nil,
		{"model", "prompt"},
		{"model", "--permission-mode=bad"},
		{"model", "--x-auto-verify"},
		{"model", "--ask=ready?"},
		{"model", "--format=json"},
		{"model", "--think=false"},
	} {
		run, _, err := NewCLI().Find([]string{"run"})
		if err != nil {
			t.Fatal(err)
		}
		if err := run.ParseFlags(append([]string{"-x", "--acp"}, args...)); err != nil {
			t.Fatal(err)
		}
		if err := run.ValidateArgs(run.Flags().Args()); err == nil || !strings.Contains(err.Error(), "--acp") {
			t.Errorf("run -x --acp %v: %v", args, err)
		}
	}
}

func TestACPHandshake(t *testing.T) {
	home := t.TempDir()
	for _, key := range []string{"HOME", "USERPROFILE", "LOCALAPPDATA"} {
		t.Setenv(key, home)
	}
	t.Setenv("OLLAMA_HOST", "http://127.0.0.1:1")
	var output bytes.Buffer
	root := NewCLI()
	root.SetArgs([]string{"run", "-x", "model", "--acp", "--hidethinking"})
	root.SetOut(&output)
	root.SetIn(strings.NewReader(`{
{"jsonrpc":"2.0","id":1,"method":"session/new","params":{}}
{"jsonrpc":"2.0","id":"init","method":"initialize","params":{"protocolVersion":999}}
{"jsonrpc":"2.0","method":"_extension","params":{}}
{"jsonrpc":"2.0","id":2,"method":"session/list"}
{"jsonrpc":"2.0","id":3,"method":"session/prompt","params":{"sessionId":"missing","prompt":[]}}
`))
	if err := root.Execute(); err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSpace(output.Bytes()), []byte("\n"))
	want := []int{-32700, -32600, 0, -32601, -32002}
	if len(lines) != len(want) {
		t.Fatalf("unexpected output %s", output.String())
	}
	for i, line := range lines {
		var got struct {
			JSONRPC string
			ID      any
			Error   struct{ Code int }
			Result  struct{ ProtocolVersion int }
		}
		if err := json.Unmarshal(line, &got); err != nil || got.JSONRPC != "2.0" || got.Error.Code != want[i] {
			t.Fatalf("reply %d: %s (%v)", i, line, err)
		}
		if want[i] == 0 && (got.ID != "init" || got.Result.ProtocolVersion != 1) {
			t.Errorf("bad handshake %s", line)
		}
	}
}

func TestACPPermission(t *testing.T) {
	const allow = `{"outcome":{"outcome":"selected","optionId":"allow"}}`
	for _, tc := range []struct {
		name, result, rpcError string
		allowed, cancelled     bool
	}{
		{"once", allow, "", true, false},
		{"missing", `{}`, "", false, false},
		{"unoffered", `{"outcome":{"outcome":"selected","optionId":"always"}}`, "", false, false},
		{"unknown outcome", `{"outcome":{"outcome":"ok","optionId":"allow"}}`, "", false, false},
		{"contradictory", allow, `{"code":-32603,"message":"client error"}`, false, false},
		{"cancelled", `{"outcome":{"outcome":"cancelled"}}`, "", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in, out := io.Pipe()
			defer in.Close()
			defer out.Close()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			a := &acpServer{out: json.NewEncoder(out), pending: make(map[string]acpPending)}
			turn := &acpTurn{server: a, session: &acpSession{id: "s"}, calls: map[string]*acpCall{"local": {id: "wire"}}, cancel: cancel}
			var req agent.ApprovalRequest
			req.AddToolCall("local", "write", "", map[string]any{"path": "note"})
			done := make(chan agent.Approval, 1)
			go func() {
				result, err := turn.PromptApproval(ctx, req)
				if err != ctx.Err() {
					t.Errorf("approval: %v", err)
				}
				done <- result
			}()
			var msg acpMessage
			if err := json.NewDecoder(in).Decode(&msg); err != nil || msg.Method != "session/request_permission" || !bytes.Contains(msg.Params, []byte(`"toolCallId":"wire"`)) {
				t.Fatalf("permission request: %+v, %v", msg, err)
			}
			reply := acpMessage{ID: msg.ID, Result: json.RawMessage(tc.result)}
			if tc.rpcError != "" {
				reply.Error = json.RawMessage(tc.rpcError)
			}
			a.resolveRequest(reply)
			if got := <-done; got.Allowed() != tc.allowed || (ctx.Err() != nil) != tc.cancelled {
				t.Errorf("approval %+v, ctx.Err()=%v", got, ctx.Err())
			}
		})
	}
}
