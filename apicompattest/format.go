package apicompattest

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"mime"
	"strings"
)

type Response struct {
	Status      int
	ContentType string
	Body        []byte
}

// Format is one compatible API: how to request a scenario, and how to check
// the response.
type Format struct {
	Name    string
	Path    string
	Request func(stream bool) []byte
	Check   func(scenario Scenario, stream bool, resp Response) error
}

func Formats() []Format {
	return []Format{AnthropicMessages, ChatCompletions, Responses}
}

type problemList []string

func (p *problemList) add(format string, args ...any) {
	*p = append(*p, fmt.Sprintf(format, args...))
}

func (p problemList) err() error {
	if len(p) == 0 {
		return nil
	}
	return errors.New(strings.Join(p, "\n"))
}

// checkStatus checks the status and content type, and reports whether the body
// is a successful response to check further.
func checkStatus(problems *problemList, scenario Scenario, stream bool, resp Response, errorMessage func(body map[string]any) string) bool {
	mediaType, _, _ := mime.ParseMediaType(resp.ContentType)
	if !stream && scenario.Ending == Error {
		if resp.Status != 500 {
			problems.add("status %d, want 500 for a failed non-streaming request", resp.Status)
		}
		if mediaType != "application/json" {
			problems.add("content type %q, want application/json for an error", resp.ContentType)
		}
		var body map[string]any
		if err := json.Unmarshal(resp.Body, &body); err != nil {
			problems.add("error body is not a JSON object: %v: %s", err, resp.Body)
		} else if message := errorMessage(body); !strings.Contains(message, ErrorMessage) {
			problems.add("error message %q, want it to contain %q", message, ErrorMessage)
		}
		return false
	}

	if resp.Status != 200 {
		problems.add("status %d, want 200: %s", resp.Status, resp.Body)
		return false
	}
	want := "application/json"
	if stream {
		want = "text/event-stream"
	}
	if mediaType != want {
		problems.add("content type %q, want %s", resp.ContentType, want)
	}
	return true
}

func compareOutput(problems *problemList, source string, want, got Output) {
	if got.Text != want.Text {
		problems.add("%s: text %q, want %q", source, got.Text, want.Text)
	}
	if got.Thinking != want.Thinking {
		problems.add("%s: thinking %q, want %q", source, got.Thinking, want.Thinking)
	}
	if len(got.ToolCalls) != len(want.ToolCalls) {
		problems.add("%s: %d tool calls %v, want %d %v", source, len(got.ToolCalls), got.ToolCalls, len(want.ToolCalls), want.ToolCalls)
		return
	}
	for i := range want.ToolCalls {
		if got.ToolCalls[i] != want.ToolCalls[i] {
			problems.add("%s: tool call %d is %v, want %v", source, i, got.ToolCalls[i], want.ToolCalls[i])
		}
	}
}

func compareItemOrder(problems *problemList, scenario Scenario, got []Kind) {
	if want := scenario.itemKinds(); fmt.Sprint(got) != fmt.Sprint(want) {
		problems.add("items in order %v, want %v (the order the model produced them)", got, want)
	}
}

func newCall(problems *problemList, name, arguments string) Call {
	canonical, err := canonicalJSON(arguments)
	if err != nil {
		problems.add("tool call %s: arguments %q are not JSON: %v", name, arguments, err)
		return Call{Name: name, Arguments: arguments}
	}
	return Call{Name: name, Arguments: canonical}
}

func canonicalJSON(raw string) (string, error) {
	if strings.TrimSpace(raw) == "" {
		raw = "{}"
	}
	var value any
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		return "", err
	}
	if _, err := decoder.Token(); err != io.EOF {
		return "", errors.New("expected a single JSON value")
	}
	encoded, err := json.Marshal(normalizeJSONNumbers(value))
	return string(encoded), err
}

func normalizeJSONNumbers(value any) any {
	switch value := value.(type) {
	case json.Number:
		return normalizeJSONNumber(value)
	case []any:
		for i, item := range value {
			value[i] = normalizeJSONNumbers(item)
		}
	case map[string]any:
		for key, item := range value {
			value[key] = normalizeJSONNumbers(item)
		}
	}
	return value
}

// Use an integer coefficient and a decimal exponent so equivalent spellings
// compare equal without rounding or expanding large exponents.
func normalizeJSONNumber(number json.Number) json.Number {
	mantissa, exponent, _ := strings.Cut(strings.ToLower(number.String()), "e")
	mantissa, negative := strings.CutPrefix(mantissa, "-")
	whole, fraction, _ := strings.Cut(mantissa, ".")
	digits := strings.TrimLeft(whole+fraction, "0")
	if digits == "" {
		return "0"
	}
	coefficient := strings.TrimRight(digits, "0")
	var power big.Int
	if exponent != "" {
		power.SetString(exponent, 10)
	}
	power.Add(&power, big.NewInt(int64(len(digits)-len(coefficient)-len(fraction))))
	if negative {
		coefficient = "-" + coefficient
	}
	if power.Sign() == 0 {
		return json.Number(coefficient)
	}
	return json.Number(coefficient + "e" + power.String())
}

func decodeObject(problems *problemList, source string, data []byte) (map[string]any, bool) {
	var object map[string]any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(&object); err != nil || object == nil {
		problems.add("%s: not a JSON object: %s", source, data)
		return nil, false
	}
	return object, true
}

func asObject(v any) map[string]any {
	object, _ := v.(map[string]any)
	return object
}

func asArray(v any) []any {
	array, _ := v.([]any)
	return array
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := n.Int64()
		return int(i), err == nil
	case float64:
		return int(n), n == float64(int(n))
	}
	return 0, false
}

func toJSON(v any) string {
	if v == nil {
		return ""
	}
	encoded, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(encoded)
}

func errorMessageOf(body map[string]any) string {
	return asString(asObject(body["error"])["message"])
}
