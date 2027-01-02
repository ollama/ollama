package agent

import (
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/internal/toolargs"
)

type eventHeader struct {
	Type EventType `json:"type"`
	EventMetadata
}

func (e Event) MarshalJSON() ([]byte, error) {
	if e.Payload == nil {
		return nil, fmt.Errorf("agent: missing event payload")
	}
	header, err := json.Marshal(eventHeader{Type: e.Type(), EventMetadata: e.EventMetadata})
	if err != nil {
		return nil, err
	}
	fields, err := json.Marshal(e.Payload)
	if err != nil {
		return nil, err
	}
	if len(fields) < 2 || fields[0] != '{' || fields[len(fields)-1] != '}' {
		return nil, fmt.Errorf("agent: invalid %s payload", e.Type())
	}
	if len(fields) == 2 {
		return header, nil
	}
	// Both encoded values are JSON objects. Join their members to retain
	// the flat wire format without decoding tool arguments to untyped maps.
	header[len(header)-1] = ','
	return append(header, fields[1:]...), nil
}

func (e *Event) UnmarshalJSON(data []byte) error {
	var h eventHeader
	if err := json.Unmarshal(data, &h); err != nil {
		return err
	}
	var payload EventPayload
	switch h.Type {
	case EventMessageDelta:
		payload = &MessageDelta{}
	case EventThinkingDelta:
		payload = &ThinkingDelta{}
	case EventToolCallDetected:
		payload = &ToolCallDetected{}
	case EventToolOutput:
		payload = &ToolOutput{}
	case EventToolStarted:
		payload = &ToolStarted{}
	case EventToolFinished:
		payload = &ToolFinished{}
	case EventCompactionStarted:
		payload = &CompactionStarted{}
	case EventCompactionProgress:
		payload = &CompactionProgress{}
	case EventCompacted:
		payload = &Compacted{}
	case EventCompactionSkipped:
		payload = &CompactionSkipped{}
	case EventVerificationStarted:
		payload = &VerificationStarted{}
	case EventVerificationComplete:
		payload = &VerificationComplete{}
	case EventRunFinished:
		payload = &RunFinished{}
	case EventError:
		payload = &RunError{}
	case EventMetrics:
		payload = &MetricsEvent{}
	case EventApprovalReviewed:
		payload = &ApprovalReviewed{}
	case EventModelRetry:
		payload = &ModelRetry{}
	default:
		return fmt.Errorf("agent: unknown event type %q", h.Type)
	}
	if err := toolargs.Unmarshal(data, payload); err != nil {
		return err
	}
	*e = Event{EventMetadata: h.EventMetadata, Payload: payload}
	return nil
}
