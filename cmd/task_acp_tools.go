package cmd

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// Each turn gets a fresh registry. Keep the built-in schemas, approval checks,
// command safety checks, and timeouts even when the client runs the operation.
func (t *acpTurn) bindTools(registry *agent.Registry) {
	caps := t.server.caps
	if caps.FS.ReadTextFile {
		t.editor.ReadText = t.readText
	}
	if caps.FS.WriteTextFile {
		t.editor.WriteText = t.writeText
	}
	t.editor.BeforeWrite = func(id string, change tools.TextChange) error {
		call := t.calls[id]
		if call.change != nil && *call.change != change {
			return errors.New("file changed since the approval preview, read it again before editing")
		}
		if !change.Protected() {
			call.change = &change
		}
		return nil
	}
	registry.VisitTools(func(tool agent.Tool) {
		switch v := tool.(type) {
		case *tools.Read:
			v.Editor = &t.editor
		case *tools.Edit:
			v.Editor = &t.editor
		case *tools.Write:
			v.Editor = &t.editor
		case *tools.Bash:
			if caps.Terminal {
				v.Terminal = t.terminal
			}
		}
	})
}

func (t *acpTurn) readText(ctx context.Context, path string) (string, error) {
	var reply struct{ Content *string }
	if err := t.request(ctx, "fs/read_text_file", acpObject{"path": path}, &reply); err != nil {
		return "", err
	}
	if reply.Content == nil {
		return "", errors.New("missing content in fs/read_text_file response")
	}
	return *reply.Content, nil
}

func (t *acpTurn) writeText(ctx context.Context, path, content string) error {
	return t.request(ctx, "fs/write_text_file", acpObject{"path": path, "content": content}, &struct{}{})
}

func acpDiff(change tools.TextChange) acpObject {
	diff := acpObject{"type": "diff", "path": change.Path, "newText": change.NewText}
	if change.Exists {
		diff["oldText"] = change.OldText
	}
	return diff
}

func (c *acpCall) content(text string, success bool) []acpObject {
	if success && c.change != nil {
		return []acpObject{acpDiff(*c.change)}
	}
	if c.terminal != "" {
		return []acpObject{{"type": "terminal", "terminalId": c.terminal}}
	}
	return []acpObject{{"type": "content", "content": acpText(text)}}
}

func (t *acpTurn) terminal(ctx context.Context, tc agent.ToolContext, args []string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	// Keep the create reply reachable briefly after cancellation so we can
	// kill and release a terminal the client has already started.
	start, cancel := context.WithTimeout(context.WithoutCancel(ctx), 3*time.Second)
	defer cancel()
	var created struct{ TerminalID string }
	if err := t.request(start, "terminal/create", acpObject{
		"command": args[0], "args": args[1:], "cwd": tc.WorkingDir, "outputByteLimit": 60000,
	}, &created); err != nil {
		return "", err
	}
	id := created.TerminalID
	if id == "" {
		return "", errors.New("missing terminalId")
	}
	params := acpObject{"terminalId": id}
	exited := false
	defer func() {
		if !exited {
			stop, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Second)
			defer cancel()
			t.request(stop, "terminal/kill", params, &struct{}{})
		}
		release, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Second)
		defer cancel()
		t.request(release, "terminal/release", params, &struct{}{})
	}()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	call := t.calls[tc.ToolCallID]
	call.terminal = id
	if err := t.update(acpObject{"sessionUpdate": "tool_call_update", "toolCallId": call.id, "content": call.content("", false)}); err != nil {
		return "", err
	}
	var status struct {
		ExitCode *int
		Signal   string
	}
	if err := t.request(ctx, "terminal/wait_for_exit", params, &status); err != nil {
		return "", err
	}
	if status.ExitCode == nil && status.Signal == "" {
		return "", errors.New("missing terminal exit status")
	}
	exited = true
	var result struct {
		Output    *string
		Truncated bool
	}
	if err := t.request(ctx, "terminal/output", params, &result); err != nil {
		return "", err
	}
	if result.Output == nil {
		return "", errors.New("missing terminal output")
	}
	text := *result.Output
	if result.Truncated {
		text = "[output truncated]\n" + text
	}
	if status.Signal != "" {
		return text, fmt.Errorf("command terminated by %s", status.Signal)
	}
	if *status.ExitCode != 0 {
		return text, fmt.Errorf("exit status %d", *status.ExitCode)
	}
	return text, nil
}
