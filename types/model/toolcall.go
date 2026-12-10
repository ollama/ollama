package model

import "encoding/json"

// ToolCallFrames describes how a renderer writes calls in an assistant turn.
type ToolCallFrames struct {
	Parsers       []string // compatible production parsers
	Triggers      []string
	Open          string // generated text before the tool name
	Arguments     string // generated text between the name and arguments
	ThinkingOpen  string // optional thought block emitted by the model
	ThinkingClose string
	Calls         []ToolCallFrame
}

type ToolCallFrame struct {
	Begin, End      string
	Style           string          // argument syntax, or empty for free text up to End
	Schema          json.RawMessage `json:",omitempty"` // nil permits any object in the selected style
	AlternateSchema json.RawMessage `json:",omitempty"` // the same argument constraints in a different key order
	Excludes        []string        // markers the parser treats as structural within a call
}
