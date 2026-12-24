package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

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
			a := &acpServer{out: json.NewEncoder(out), pending: make(map[string]chan acpMessage)}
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
