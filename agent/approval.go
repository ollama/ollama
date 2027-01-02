package agent

import (
	"context"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
)

type ApprovalRequest struct {
	RunID      string
	WorkingDir string
	// Task is the latest user message.
	Task  string
	Calls []ApprovalToolCall
	// DeniedReview explains why Auto escalated to a human.
	DeniedReview *ReviewDecision
}

func (r *ApprovalRequest) AddToolCall(id, name, scope string, args map[string]any) *ApprovalToolCall {
	r.Calls = append(r.Calls, ApprovalToolCall{
		ToolCallID:    id,
		ToolName:      name,
		Args:          args,
		ApprovalScope: scope,
	})
	return &r.Calls[len(r.Calls)-1]
}

type ApprovalToolCall struct {
	ToolCallID    string
	ToolName      string
	Args          map[string]any
	ApprovalScope string
	// RequireUser prevents Auto from granting this action on the user's behalf.
	RequireUser bool
}

type ApprovalDecision interface{ approvalDecision() }

type approvalAction uint8

const (
	// Deny ends the turn. DenyAndContinue returns a refusal to the model.
	// DenyCalls does too, but still runs calls that needed no approval.
	Deny approvalAction = iota
	DenyAndContinue
	DenyCalls
	ApproveOnce
	ApproveAll
)

func (approvalAction) approvalDecision() {}

// ApproveScopes permits the requested batch and remembers these exact scopes.
type ApproveScopes []string

func (ApproveScopes) approvalDecision() {}

func (scopes ApproveScopes) valid() bool {
	if len(scopes) == 0 {
		return false
	}
	for _, scope := range scopes {
		if strings.TrimSpace(scope) == "" {
			return false
		}
	}
	return true
}

// A scoped grant must cover the entire batch without granting unrelated scopes.
func (scopes ApproveScopes) matches(calls []ApprovalToolCall) bool {
	if !scopes.valid() {
		return false
	}
	pending := make(map[string]bool, len(calls))
	for _, call := range calls {
		pending[call.ApprovalScope] = true
	}
	for _, scope := range scopes {
		if _, requested := pending[scope]; !requested {
			return false
		}
		pending[scope] = false
	}
	for _, missing := range pending {
		if missing {
			return false
		}
	}
	return true
}

// AskEach approves nothing yet. The agent asks about each call just before it
// runs, so the person sees how one went before the next. A refusal skips the rest.
type AskEach func(context.Context, ApprovalToolCall) (Approval, error)

func (AskEach) approvalDecision() {}

// A zero Approval denies the batch and ends the turn.
type Approval struct {
	Decision ApprovalDecision
	Reason   string
	// Review carries the model verdict, including after escalation to a human.
	Review *ReviewDecision
}

func (a Approval) Allowed() bool {
	switch decision := a.Decision.(type) {
	case approvalAction:
		return decision == ApproveOnce || decision == ApproveAll
	case ApproveScopes:
		return decision.valid()
	default:
		return false
	}
}

type ApprovalPrompter interface {
	PromptApproval(context.Context, ApprovalRequest) (Approval, error)
}

type ApprovalMode int

const (
	ApprovalModeReview ApprovalMode = iota
	ApprovalModeAuto
	ApprovalModeFull
)

func (mode ApprovalMode) String() string {
	switch mode {
	case ApprovalModeAuto:
		return "auto"
	case ApprovalModeFull:
		return "full"
	default:
		return "ask"
	}
}

type ApprovalState struct {
	mu     sync.RWMutex
	mode   ApprovalMode
	scopes map[string]bool
}

func (s *ApprovalState) Set(allowAll bool, scopes map[string]bool) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.mode = ApprovalModeReview
	if allowAll {
		s.mode = ApprovalModeFull
	}
	s.scopes = cloneApprovalScopes(scopes)
}

// ClearScopes forgets remembered actions without changing the permission mode.
func (s *ApprovalState) ClearScopes() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.scopes = nil
}

// Cycle changes permissions for subsequent approvals, even during a turn.
func (s *ApprovalState) Cycle(hasReviewer bool) ApprovalMode {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case s.mode == ApprovalModeFull:
		s.mode = ApprovalModeReview
	case s.mode == ApprovalModeAuto || !hasReviewer:
		s.mode = ApprovalModeFull
	default:
		s.mode = ApprovalModeAuto
	}
	return s.mode
}

func (s *ApprovalState) SetMode(mode ApprovalMode) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch mode {
	case ApprovalModeAuto, ApprovalModeFull:
		s.mode = mode
	default:
		s.mode = ApprovalModeReview
	}
}

func (s *ApprovalState) Mode() ApprovalMode {
	if s == nil {
		return ApprovalModeReview
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.mode
}

// EffectiveMode reports how the next approval will be handled. An Auto
// preference resumes automatically when a reviewer becomes available.
func (s *ApprovalState) EffectiveMode(hasReviewer bool) ApprovalMode {
	return s.Mode().effective(hasReviewer)
}

func (mode ApprovalMode) effective(hasReviewer bool) ApprovalMode {
	if mode == ApprovalModeAuto && !hasReviewer {
		return ApprovalModeReview
	}
	return mode
}

func (s *ApprovalState) GrantAll() {
	s.SetMode(ApprovalModeFull)
}

func (s *ApprovalState) AllGranted() bool {
	return s.Mode() == ApprovalModeFull
}

func (s *ApprovalState) Allows(scope string) bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.mode == ApprovalModeFull || (scope != "" && s.scopes[scope])
}

func (s *ApprovalState) Apply(result Approval) {
	if s == nil {
		return
	}
	switch decision := result.Decision.(type) {
	case approvalAction:
		if decision == ApproveAll {
			s.GrantAll()
		}
	case ApproveScopes:
		if decision.valid() {
			s.GrantScopes(decision)
		}
	}
}

func (s *ApprovalState) GrantScopes(scopes []string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, scope := range scopes {
		if strings.TrimSpace(scope) == "" {
			continue
		}
		if s.scopes == nil {
			s.scopes = make(map[string]bool, len(scopes))
		}
		s.scopes[scope] = true
	}
}

func cloneApprovalScopes(src map[string]bool) map[string]bool {
	if len(src) == 0 {
		return nil
	}
	dst := make(map[string]bool, len(src))
	for scope, allowed := range src {
		if allowed {
			dst[scope] = true
		}
	}
	return dst
}

// taskContent is what the user asked for in a run's messages, including ones sent while it worked.
func taskContent(messages []api.Message) string {
	var asked []string
	for _, msg := range messages {
		if msg.Role == "user" && msg.Content != "" {
			asked = append(asked, msg.Content)
		}
	}
	return strings.Join(asked, "\n\n")
}

func latestUserMessageContent(messages []api.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			return messages[i].Content
		}
	}
	return ""
}

func (s *Session) allows(scope string) bool {
	if s == nil || s.ApprovalState == nil {
		return false
	}
	return s.ApprovalState.Allows(scope)
}

func (s *Session) effectiveApprovalMode(ctx context.Context) ApprovalMode {
	if p, ok := s.ApprovalPrompter.(interface {
		EffectiveMode(ctx context.Context) ApprovalMode
	}); ok {
		return p.EffectiveMode(ctx)
	}
	return s.ApprovalState.Mode()
}

func (s *Session) authorizeToolCalls(ctx context.Context, req ApprovalRequest) (Approval, error) {
	if s == nil || len(req.Calls) == 0 || (s.ApprovalState != nil && s.ApprovalState.AllGranted()) {
		return Approval{Decision: ApproveOnce}, nil
	}
	if s.ApprovalPrompter == nil {
		return Approval{Decision: Deny, Reason: "Tool execution requires approval, but no approval prompter is available."}, nil
	}

	result, err := s.ApprovalPrompter.PromptApproval(ctx, req)
	if err != nil {
		return Approval{}, err
	}
	return s.applyApproval(result, req.Calls), nil
}

func (s *Session) applyApproval(result Approval, calls []ApprovalToolCall) Approval {
	if scopes, ok := result.Decision.(ApproveScopes); ok && !scopes.matches(calls) {
		result.Decision, result.Reason = Deny, "Invalid scoped approval."
		return result
	}
	s.ApprovalState.Apply(result)
	return result
}
