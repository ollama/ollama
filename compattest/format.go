package compattest

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"mime"
	"strings"
)

// Response is the HTTP response an endpoint gave to a scenario request.
type Response struct {
	Status      int
	ContentType string
	Body        []byte
}

// Format is one compatible API: the request that asks for a scenario's output
// and the rules its response must follow.
type Format struct {
	Name string
	Path string
	// Request returns a request body for the format, declaring the tools that
	// scenario tool calls use.
	Request func(stream bool) []byte
	// Check returns an error describing every rule the response breaks.
	Check func(s Scenario, stream bool, r Response) error
}

// Formats returns every format.
func Formats() []Format {
	return []Format{AnthropicMessages, ChatCompletions, Responses}
}

// problems collects rule violations.
type problems []string

func (p *problems) addf(format string, args ...any) {
	*p = append(*p, fmt.Sprintf(format, args...))
}

func (p problems) err() error {
	if len(p) == 0 {
		return nil
	}
	return errors.New(strings.Join(p, "\n"))
}

// checkEnvelope checks the status and content type, and reports whether the
// body holds a successful response worth checking further. A non-streaming
// request for a scenario ending in [Error] must get an HTTP 500 JSON error
// whose message the format's errorMessage function extracts.
func checkEnvelope(p *problems, s Scenario, stream bool, r Response, errorMessage func(body map[string]any) string) bool {
	mediaType, _, _ := mime.ParseMediaType(r.ContentType)
	if !stream && s.Ending == Error {
		if r.Status != 500 {
			p.addf("status %d, want 500 for a failed non-streaming request", r.Status)
		}
		if mediaType != "application/json" {
			p.addf("content type %q, want application/json for an error", r.ContentType)
		}
		var body map[string]any
		if err := json.Unmarshal(r.Body, &body); err != nil {
			p.addf("error body is not a JSON object: %v: %s", err, r.Body)
		} else if msg := errorMessage(body); !strings.Contains(msg, ErrorMessage) {
			p.addf("error message %q, want it to contain %q", msg, ErrorMessage)
		}
		return false
	}

	if r.Status != 200 {
		p.addf("status %d, want 200: %s", r.Status, r.Body)
		return false
	}
	want := "application/json"
	if stream {
		want = "text/event-stream"
	}
	if mediaType != want {
		p.addf("content type %q, want %s", r.ContentType, want)
	}
	return true
}

// compareOutput checks the output a client assembled against the scenario's.
// where says which part of the response the output came from.
func compareOutput(p *problems, where string, want, got Output) {
	if got.Text != want.Text {
		p.addf("%s: text %q, want %q", where, got.Text, want.Text)
	}
	if got.Thinking != want.Thinking {
		p.addf("%s: thinking %q, want %q", where, got.Thinking, want.Thinking)
	}
	if len(got.ToolCalls) != len(want.ToolCalls) {
		p.addf("%s: %d tool calls %v, want %d %v", where, len(got.ToolCalls), got.ToolCalls, len(want.ToolCalls), want.ToolCalls)
		return
	}
	for i := range want.ToolCalls {
		if got.ToolCalls[i] != want.ToolCalls[i] {
			p.addf("%s: tool call %d is %v, want %v", where, i, got.ToolCalls[i], want.ToolCalls[i])
		}
	}
}

// compareKinds checks that output items appear in the order the model
// produced them.
func compareKinds(p *problems, s Scenario, got []Kind) {
	want := s.kinds()
	if fmt.Sprint(got) != fmt.Sprint(want) {
		p.addf("items in order %v, want %v (the order the model produced them)", got, want)
	}
}

// call builds a Call, canonicalizing its arguments.
func call(p *problems, name, arguments string) Call {
	canonical, err := canonicalJSON(arguments)
	if err != nil {
		p.addf("tool call %s: arguments %q are not JSON: %v", name, arguments, err)
		return Call{Name: name, Arguments: arguments}
	}
	return Call{Name: name, Arguments: canonical}
}

// canonicalJSON re-encodes a JSON value with sorted object keys and no
// insignificant whitespace.
func canonicalJSON(s string) (string, error) {
	if strings.TrimSpace(s) == "" {
		s = "{}"
	}
	var v any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		return "", err
	}
	b, err := json.Marshal(v)
	return string(b), err
}

// decodeObject decodes a JSON object, recording a problem if it isn't one.
func decodeObject(p *problems, where string, data []byte) (map[string]any, bool) {
	var m map[string]any
	d := json.NewDecoder(bytes.NewReader(data))
	d.UseNumber()
	if err := d.Decode(&m); err != nil || m == nil {
		p.addf("%s: not a JSON object: %s", where, data)
		return nil, false
	}
	return m, true
}

// Helpers for reading decoded JSON without a cascade of type assertions.

func obj(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func arr(v any) []any {
	a, _ := v.([]any)
	return a
}

func str(v any) string {
	s, _ := v.(string)
	return s
}

// num returns a JSON number as an int, and whether it was one.
func num(v any) (int, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := n.Int64()
		return int(i), err == nil
	case float64:
		return int(n), n == float64(int(n))
	}
	return 0, false
}

// jsonString returns v as compact JSON, for tool arguments sent as objects.
func jsonString(v any) string {
	if v == nil {
		return ""
	}
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(b)
}

func errorMessageAt(body map[string]any) string {
	return str(obj(body["error"])["message"])
}
