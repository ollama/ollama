package chat

import (
	"context"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

type approvalMsg struct {
	req      agent.ApprovalRequest
	trustDir string
	answer   chan agent.Approval
}

type TrustPrompter interface {
	TrustFolder(ctx context.Context, dir string) (bool, error)
}

var _, _ TrustPrompter = (*turn)(nil), TerminalTrustPrompter{}

type reviewerMsg struct {
	reviewer string
	window   int
}

type doneMsg struct {
	reply Reply
	err   error
}

type turn struct {
	permissionsEdited bool // Owned by the event loop.
	command           bool
	replacing         *replacement
	request           *api.ChatRequest
	parent            context.Context //nolint:containedctx // The UI drains final outcomes until the program exits.
	ctx               context.Context //nolint:containedctx // Esc cancels only this worker and its in-flight approval.
	cancel            context.CancelFunc
	events            chan tea.Msg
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
	// Deliver each canceled call's final outcome before doneMsg.
	if _, final := event.Payload.(*agent.ToolFinished); final {
		return t.send(t.parent, event)
	}
	return t.send(t.ctx, event)
}

func (t *turn) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	return t.prompt(ctx, approvalMsg{req: req})
}

func (t *turn) TrustFolder(ctx context.Context, dir string) (bool, error) {
	answer, err := t.prompt(ctx, approvalMsg{trustDir: dir})
	return answer.Allowed(), err
}

func (t *turn) prompt(ctx context.Context, msg approvalMsg) (agent.Approval, error) {
	msg.answer = make(chan agent.Approval, 1)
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

func (t *turn) ReportReviewer(ctx context.Context, reviewer string, window int) error {
	return t.send(ctx, reviewerMsg{reviewer: reviewer, window: window})
}

func (t *turn) ReportRequest(ctx context.Context, req api.ChatRequest) error {
	return t.send(ctx, req)
}

// Esc cancels the worker. Keep draining on the parent context until doneMsg arrives.
func startTurn(parent context.Context, exec Execute, in Input, onPanic func()) *turn {
	ctx, cancel := context.WithCancel(parent)
	t := &turn{parent: parent, ctx: ctx, cancel: cancel, events: make(chan tea.Msg, 32)}
	_, t.command = in.Command.(Work)
	go func() {
		defer onPanic()
		reply, err := exec(ctx, in, t, t)
		_ = t.send(parent, doneMsg{reply, err})
	}()
	return t
}

// streamFrame is everything that has come so far, up to the first event of another
// kind, so approvals and tool events stay in order.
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
		if !ok {
			return msg
		}
		firstText, stream := streamChunk(first, first)
		if !stream {
			return first
		}
		var text strings.Builder
		text.WriteString(firstText)
		msg = nil
		for text.Len() < 64<<10 { // However fast it comes, it has to show.
			select {
			case msg = <-events:
				if next, ok := msg.(agent.Event); ok {
					if chunk, matches := streamChunk(first, next); matches {
						text.WriteString(chunk)
						msg = nil
						continue
					}
				}
			default:
			}
			break
		}
		// Other sinks also receive the original payload. Build the display
		// frame without mutating it.
		switch data := first.Payload.(type) {
		case *agent.MessageDelta:
			first.Payload = &agent.MessageDelta{Content: text.String()}
		case *agent.ThinkingDelta:
			first.Payload = &agent.ThinkingDelta{Thinking: text.String()}
		case *agent.ToolOutput:
			frame := *data
			frame.Content = text.String()
			first.Payload = &frame
		}
		return streamFrame{delta: first, next: msg}
	}
}

func streamChunk(first, next agent.Event) (string, bool) {
	if first.EventMetadata != next.EventMetadata || first.Type() != next.Type() {
		return "", false
	}
	switch data := next.Payload.(type) {
	case *agent.MessageDelta:
		return data.Content, true
	case *agent.ThinkingDelta:
		return data.Thinking, true
	case *agent.ToolOutput:
		source, ok := first.Payload.(*agent.ToolOutput)
		return data.Content, ok && source.ToolCallID == data.ToolCallID && source.ToolName == data.ToolName
	default:
		return "", false
	}
}
