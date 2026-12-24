package agent

import "testing"

func TestRegistryRejectsDuplicateTool(t *testing.T) {
	var registry Registry
	first := &namedApprovalTestTool{name: "read"}
	registry.Register(first)
	defer func() {
		if recover() == nil {
			t.Fatal("duplicate tool registration succeeded")
		}
		if got, ok := registry.Get("read"); !ok || got != first {
			t.Fatal("the duplicate registration replaced the original tool")
		}
	}()
	registry.Register(&namedApprovalTestTool{name: "read"})
}

func TestSessionApplyApprovalScopes(t *testing.T) {
	session := &Session{ApprovalState: &ApprovalState{}}
	result := Approval{Decision: ApproveScopes{"edit", "bash\x00pwd"}}

	session.ApprovalState.Apply(result)

	if !result.Allowed() {
		t.Fatal("scoped approval should allow the current request")
	}
	if !session.allows("edit") || !session.allows("bash\x00pwd") {
		t.Fatal("scoped approval was not saved")
	}
	if session.allows("bash") || session.allows("bash\x00ls") {
		t.Fatal("shell approval was too broad")
	}
	if session.ApprovalState.AllGranted() {
		t.Fatal("allow all = true, want false for scoped approval")
	}
}

func TestSessionApplyApprovalAllowAll(t *testing.T) {
	session := &Session{ApprovalState: &ApprovalState{}}
	result := Approval{Decision: ApproveAll}

	session.ApprovalState.Apply(result)

	if !result.Allowed() || !session.allows("anything") {
		t.Fatalf("allow all = %v result = %#v, want allow all", session.ApprovalState.AllGranted(), result)
	}
}

func TestInvalidApprovalsFailClosed(t *testing.T) {
	request := ApprovalRequest{}
	request.AddToolCall("1", "write", "one", nil)
	request.AddToolCall("2", "write", "two", nil)
	for _, decision := range []ApprovalDecision{nil, approvalAction(99), ApproveScopes{}, ApproveScopes{"one", ""}, ApproveScopes{"one"}, ApproveScopes{"one", "two", "extra"}} {
		var state ApprovalState
		s := Session{ApprovalState: &state, ApprovalPrompter: &recordingApprovalPrompter{results: []Approval{{Decision: decision}}}}
		got, err := s.authorizeToolCalls(t.Context(), request)
		if err != nil || got.Allowed() || got.Decision == DenyAndContinue || state.AllGranted() || state.Allows("one") || state.Allows("extra") {
			t.Fatalf("decision %#v yielded %+v, error %v", decision, got, err)
		}
	}
}

func TestApprovalCyclePreservesRememberedScopes(t *testing.T) {
	const scope = "bash\x00/project\x00pwd"
	var state ApprovalState
	state.Set(true, map[string]bool{scope: true})
	for _, step := range []struct {
		hasReviewer bool
		want        ApprovalMode
	}{
		{true, ApprovalModeReview},
		{true, ApprovalModeAuto},
		{true, ApprovalModeFull},
		{false, ApprovalModeReview},
		{false, ApprovalModeFull},
	} {
		if got := state.Cycle(step.hasReviewer); got != step.want || state.Mode() != step.want {
			t.Fatalf("cycling permissions with reviewer=%t returned %v and stored %v, want %v", step.hasReviewer, got, state.Mode(), step.want)
		}
		if !state.Allows(scope) || state.Allows("other") != (step.want == ApprovalModeFull) {
			t.Fatalf("unexpected scope grants in %v mode", step.want)
		}
	}
}
