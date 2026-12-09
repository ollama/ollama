package chat

import (
	"context"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
)

type approvalMsg struct {
	req    agent.ApprovalRequest
	answer chan agent.Approval
}

type doneMsg struct {
	reply Reply
	err   error
}

type turn struct {
	parent context.Context
	ctx    context.Context
	cancel context.CancelFunc
	events chan tea.Msg
}

func (t *turn) send(ctx context.Context, msg tea.Msg) error {
	select {
	case t.events <- msg:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (t *turn) Emit(event agent.Event) error {
	// A canceled batch still settles each call. Deliver those outcomes in
	// order before doneMsg, even when Esc stopped the worker.
	if event.Type == agent.EventToolFinished {
		return t.send(t.parent, event)
	}
	return t.send(t.ctx, event)
}

func (t *turn) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	msg := approvalMsg{req, make(chan agent.Approval, 1)}
	if err := t.send(ctx, msg); err != nil {
		return agent.Approval{}, err
	}
	select {
	case result := <-msg.answer:
		return result, nil
	case <-ctx.Done():
		return agent.Approval{}, ctx.Err()
	}
}

// The worker runs on a child context. The UI keeps draining the channel
// after Esc so it can receive doneMsg and release the active turn.
func startTurn(parent context.Context, exec Execute, in Input) *turn {
	ctx, cancel := context.WithCancel(parent)
	t := &turn{parent: parent, ctx: ctx, cancel: cancel, events: make(chan tea.Msg, 32)}
	go func() {
		reply, err := exec(ctx, in, t, t)
		_ = t.send(parent, doneMsg{reply, err})
	}()
	return t
}

// Hold at most one display frame of adjacent text. Stop immediately at a
// boundary so a tool, approval or final reply can never overtake its text.
type streamFrame struct {
	delta agent.Event
	next  tea.Msg
}

func (t *turn) wait() tea.Cmd {
	events, ctx := t.events, t.parent
	return func() tea.Msg {
		var msg tea.Msg
		select {
		case msg = <-events:
		case <-ctx.Done():
			return nil
		}
		first, ok := msg.(agent.Event)
		if !ok || (first.Type != agent.EventMessageDelta && first.Type != agent.EventThinkingDelta && first.Type != agent.EventToolOutput) {
			return msg
		}
		timer := time.NewTimer(time.Second / 60)
		defer timer.Stop()
		var text strings.Builder
		current := first
		for {
			if first.Type == agent.EventThinkingDelta {
				text.WriteString(current.Thinking)
			} else {
				text.WriteString(current.Content)
			}
			select {
			case msg = <-events:
				current, ok = msg.(agent.Event)
				if ok && current.Type == first.Type {
					continue
				}
			case <-timer.C:
				msg = nil
			case <-ctx.Done():
				return nil
			}
			if first.Type == agent.EventThinkingDelta {
				first.Thinking = text.String()
			} else {
				first.Content = text.String()
			}
			return streamFrame{delta: first, next: msg}
		}
	}
}
