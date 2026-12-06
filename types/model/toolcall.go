package model

import "encoding/json"

// ToolCallFrames describes how a renderer writes calls in an assistant turn.
type ToolCallFrames struct {
	Parsers       []string // compatible production parsers
	Triggers      []string
	ThinkingOpen  string // optional thought block emitted by the model
	ThinkingClose string
	FunctionOnly  bool // the wire format cannot express a declared argument schema
	Calls         []ToolCallFrame
}

type ToolCallFrame struct {
	Begin, End      string
	Style           string          // argument syntax, or empty for free text up to End
	Schema          json.RawMessage // nil permits any object in the selected style
	AlternateSchema json.RawMessage // the same argument constraints in a different key order
	Excludes        []string        // markers the parser treats as structural within a call
}
