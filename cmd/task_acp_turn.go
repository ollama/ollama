package cmd

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

type acpBlock struct {
	Type string
	Text string
	Name string
	URI  string
}

func acpPrompt(blocks []acpBlock) (string, error) {
	var parts []string
	for _, b := range blocks {
		switch b.Type {
		case "text":
			parts = append(parts, b.Text)
		case "resource_link":
			if b.Name == "" || b.URI == "" {
				return "", errors.New("resource_link requires a name and URI")
			}
			// A URI is a reference. Fetching it must go through tool approval.
			parts = append(parts, fmt.Sprintf("[Resource %q: %q]", b.Name, b.URI))
		default:
			return "", errors.New("only text and resource_link prompts are supported")
		}
	}
	text := strings.Join(parts, "\n")
	if strings.TrimSpace(text) == "" {
		return "", errors.New("empty prompt")
	}
	return text, nil
}

// Keep slow daemons off the critical path. Auto approval independently
// checks the runner without relying on this best-effort context estimate.
const acpAllocationWait = 4 * time.Millisecond

func (t *acpTurn) run(ctx context.Context, text string) (string, error) {
	if store := t.server.store; store != nil {
		if err := store.Check(ctx, t.session.id, t.session.revision); err != nil {
			if ctx.Err() != nil {
				return "cancelled", nil
			}
			return "", err
		}
	}
	reason, err := t.execute(ctx, text)
	// Even a cancelled turn can contain completed tool calls. Checkpoint
	// before acknowledging the turn or releasing it on close.
	saveCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 3*time.Second)
	defer cancel()
	return reason, errors.Join(err, t.server.saveSession(saveCtx, t.session))
}

func (t *acpTurn) execute(ctx context.Context, text string) (string, error) {
	task := &t.session.task
	if !task.cloud {
		lookup, cancel := context.WithTimeout(ctx, acpAllocationWait)
		task.checkAllocation(lookup)
		cancel()
	}
	core, opts := task.core(t.session.mcp.tools...)
	if strings.HasPrefix(text, "/") {
		if handled, err := t.command(ctx, text, core, opts); handled {
			if ctx.Err() == nil {
				return "end_turn", err
			}
			return "cancelled", nil
		}
		if task.enabled() && task.skills != nil {
			name := strings.Fields(text)[0]
			if _, err := task.skills.Load(strings.TrimPrefix(name, "/")); err == nil {
				opts.SkillName = strings.TrimPrefix(name, "/")
				text = skillPrompt(opts.SkillName, strings.TrimSpace(strings.TrimPrefix(text, name)))
			}
		}
	}
	t.bindTools(core.Tools)
	core.ApprovalPrompter = taskApproval{session: task, next: t}
	core.EventSinks = []agent.EventSink{agent.EventSinkFunc(func(e agent.Event) error {
		return t.emit(ctx, e)
	})}
	opts.ChatID = t.session.id
	opts.NewMessages = []api.Message{{Role: "user", Content: text}}
	result, err := core.Run(ctx, opts)
	for _, call := range t.calls {
		t.update(acpObject{"sessionUpdate": "tool_call_update", "toolCallId": call.id, "status": "failed"})
	}
	if result != nil {
		task.conversation.prompt = result.Messages
		if ctx.Err() == nil && t.used > 0 {
			t.sampleAllocation(ctx)
			if t.allocation != nil {
				select {
				case size := <-t.allocation:
					task.setAllocation(size)
				case <-time.After(acpAllocationWait):
				case <-ctx.Done():
					return "cancelled", nil
				}
			}
			if err := t.usage(t.used); err != nil {
				return "", err
			}
		}
	}
	switch {
	case errors.Is(ctx.Err(), context.Canceled) || errors.Is(err, context.Canceled) || result != nil && result.Status == agent.RunStatusCanceled:
		return "cancelled", nil
	case err != nil:
		return "", err
	case result.Status == agent.RunStatusDenied:
		return "refusal", nil
	case result.Latest.DoneReason == "length":
		return "max_tokens", nil
	default:
		return "end_turn", nil
	}
}

func (t *acpTurn) update(update acpObject) error {
	return t.server.send(acpObject{"method": "session/update", "params": acpObject{
		"sessionId": t.session.id, "update": update,
	}})
}

func acpText(text string) acpObject {
	return acpObject{"type": "text", "text": text}
}

func (t *acpTurn) tool(id, name string, args map[string]any) acpObject {
	kind, title := "other", name
	var locations []acpObject
	switch name {
	case "read", "write", "edit":
		kind = "edit"
		if name == "read" {
			kind = "read"
		}
		if path, _ := args["path"].(string); path != "" {
			title += " " + path
			if !filepath.IsAbs(path) {
				path = filepath.Join(t.session.task.dir, path)
			}
			locations = []acpObject{{"path": path}}
		}
	case "bash", "powershell":
		kind = "execute"
		if command, _ := args["command"].(string); command != "" {
			title = command
		}
	}
	call := acpObject{"toolCallId": t.calls[id].id, "name": name, "title": title, "kind": kind, "status": "pending", "rawInput": args}
	if len(locations) != 0 {
		call["locations"] = locations
	}
	return call
}

// A prompt can load or resize the runner. Overlap the refresh with the
// stream and only apply it on the turn worker.
func (t *acpTurn) sampleAllocation(ctx context.Context) {
	task := &t.session.task
	if task.cloud || t.allocation != nil {
		return
	}
	ch := make(chan int, 1)
	t.allocation = ch
	client, model := task.client, task.opts.Model
	go func() { ch <- activeAllocation(ctx, client, model) }()
}

func (t *acpTurn) emit(ctx context.Context, e agent.Event) error {
	switch data := e.Payload.(type) {
	case *agent.MetricsEvent:
		if m := data.Metrics; m != nil && m.PromptEvalCount > 0 {
			t.used = m.PromptEvalCount + m.EvalCount
		}
	case *agent.Compacted:
		t.allocation = nil
		t.used = 0
		return t.compacted(data.Content, data.AfterTokens)
	case *agent.MessageDelta:
		t.sampleAllocation(ctx)
		return t.update(acpObject{"sessionUpdate": "agent_message_chunk", "content": acpText(data.Content)})
	case *agent.ThinkingDelta:
		t.sampleAllocation(ctx)
		if !t.server.hideThinking {
			return t.update(acpObject{"sessionUpdate": "agent_thought_chunk", "content": acpText(data.Thinking)})
		}
	case *agent.ToolCallDetected:
		for _, c := range data.ToolCalls {
			// Model call IDs may repeat across rounds. ACP IDs span the session.
			if _, exists := t.calls[c.ID]; exists {
				return errors.New("model returned a duplicate pending tool call")
			}
			t.calls[c.ID] = &acpCall{id: uuid.NewString()}
			call := t.tool(c.ID, c.Function.Name, c.Function.Arguments.ToMap())
			call["sessionUpdate"] = "tool_call"
			if err := t.update(call); err != nil {
				return err
			}
		}
	case *agent.ApprovalReviewed:
		for _, id := range data.ToolCallIDs {
			t.calls[id].review = data.Review
		}
	case *agent.ToolStarted:
		return t.update(acpObject{"sessionUpdate": "tool_call_update", "toolCallId": t.calls[data.ToolCallID].id, "status": "in_progress"})
	case *agent.ToolOutput:
		call := t.calls[data.ToolCallID]
		// Without a client terminal, content updates replace the prior snapshot.
		if call != nil && data.Content != "" && len(call.output) < 60_000 {
			call.output += data.Content
			if time.Since(call.lastOutput) < 50*time.Millisecond {
				return nil
			}
			call.lastOutput = time.Now()
			return t.update(acpObject{
				"sessionUpdate": "tool_call_update", "toolCallId": call.id,
				"content": []acpObject{{"type": "content", "content": acpText(call.output)}},
			})
		}
	case *agent.ToolFinished:
		t.allocation = nil
		status := "completed"
		if data.ToolStatus != agent.ToolStatusDone {
			status = "failed"
		}
		call := t.calls[data.ToolCallID]
		delete(t.calls, data.ToolCallID)
		output := acpObject{"status": data.ToolStatus, "content": data.Content}
		if r := call.review; r != nil {
			output["review"] = acpObject{"model": r.Model, "outcome": r.Outcome, "risk": r.Risk, "rationale": r.Rationale}
		}
		return t.update(acpObject{
			"sessionUpdate": "tool_call_update", "toolCallId": call.id, "status": status,
			"content":   call.content(data.Content, data.ToolStatus == agent.ToolStatusDone),
			"rawOutput": output,
		})
	}
	return nil
}

func (t *acpTurn) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	for _, call := range req.Calls {
		allow, err := t.permission(ctx, call, req.DeniedReview)
		if err != nil {
			return agent.Approval{}, err
		}
		if !allow {
			return agent.Approval{Decision: agent.DenyAndContinue, Reason: "Client declined tool execution."}, nil
		}
	}
	return agent.Approval{Decision: agent.ApproveOnce}, nil
}

func (t *acpTurn) permission(ctx context.Context, c agent.ApprovalToolCall, review *agent.ReviewDecision) (bool, error) {
	tool := t.tool(c.ToolCallID, c.ToolName, c.Args)
	var content []acpObject
	if review != nil {
		content = append(content, acpObject{"type": "content", "content": acpText(review.Model + ": " + review.Rationale)})
	}
	if c.ToolName == "edit" || c.ToolName == "write" {
		change, err := t.editor.Preview(ctx, t.session.task.dir, c.ToolName, c.Args)
		if err == nil {
			t.calls[c.ToolCallID].change = &change
			content = append(content, acpDiff(change))
		}
	}
	if len(content) > 0 {
		tool["content"] = content
	}
	var result struct {
		Outcome struct{ Outcome, OptionID string }
	}
	err := t.request(ctx, "session/request_permission", acpObject{
		"toolCall": tool,
		"options": []acpObject{
			{"kind": "allow_once", "optionId": "allow", "name": "Allow once"},
			{"kind": "reject_once", "optionId": "reject", "name": "Reject"},
		},
	}, &result)
	if err != nil {
		return false, ctx.Err()
	}
	if result.Outcome.Outcome == "cancelled" {
		t.cancel()
		return false, context.Canceled
	}
	return result.Outcome.Outcome == "selected" && result.Outcome.OptionID == "allow", nil
}
