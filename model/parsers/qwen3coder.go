package parsers

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"log/slog"
	"math"
	"math/big"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwenParserState int

const (
	toolOpenTag  = "<tool_call>"
	toolCloseTag = "</tool_call>"

	qwenFunctionOpen   = "<function="
	qwenFunctionClose  = "</function>"
	qwenParameterOpen  = "<parameter="
	qwenParameterClose = "</parameter>"
)

const (
	qwenParserState_LookingForToolStart qwenParserState = iota
	qwenParserState_CollectingToolContent
)

type Qwen3CoderParser struct {
	state                qwenParserState
	acc                  strings.Builder
	tools                []api.Tool
	callIndex            int
	toolScan             int
	parameter            bool
	constrainedToolCalls bool
}

func (p *Qwen3CoderParser) HasToolSupport() bool {
	return true
}

func (p *Qwen3CoderParser) HasThinkingSupport() bool {
	return false
}

func (p *Qwen3CoderParser) ThinkingClose() []string {
	return nil
}

func (p *Qwen3CoderParser) PreservedTokens() []string {
	return []string{
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen3CoderParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.tools = tools
	p.callIndex = 0
	p.constrainedToolCalls = false
	return tools // Qwen doesn't modify tools
}

// SetConstrainedToolCalls lets the parser trust the grammar's parameter
// boundaries, even for arguments that have no declared type.
func (p *Qwen3CoderParser) SetConstrainedToolCalls(active bool) {
	p.constrainedToolCalls = active
}

func (p *Qwen3CoderParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.acc.WriteString(s)

	events := p.parseEvents()
	if done {
		switch p.state {
		case qwenParserState_LookingForToolStart:
			if p.acc.Len() > 0 {
				events = append(events, qwenEventContent{content: p.acc.String()})
			}
		case qwenParserState_CollectingToolContent:
			if p.constrainedToolCalls {
				break
			}
			events = append(events, qwenEventContent{content: toolOpenTag + p.acc.String()})
		}
		p.acc.Reset()
		p.state = qwenParserState_LookingForToolStart
	}

	var toolCalls []api.ToolCall
	var sb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			var toolCall api.ToolCall
			var err error
			if p.constrainedToolCalls {
				toolCall, err = p.parseConstrainedToolCall(event)
			} else {
				toolCall, err = parseToolCall(event, p.tools)
			}
			if err != nil {
				slog.Warn("qwen tool call parsing failed")
				slog.Debug("qwen tool call parsing error", "error", err)
				return "", "", nil, err
			}
			toolCall.Function.Index = p.callIndex
			p.callIndex++
			toolCalls = append(toolCalls, toolCall)
		case qwenEventContent:
			// TODO(drifkin): if the same turn contains multiple interleaved content
			// events, we naively append them together here. See the note below about
			// `qwenEvent`s for more details
			sb.WriteString(event.content)
		}
	}

	return sb.String(), "", toolCalls, nil
}

func (p *Qwen3CoderParser) parseEvents() []qwenEvent {
	var all []qwenEvent

	keepLooping := true
	for keepLooping {
		var events []qwenEvent
		events, keepLooping = eat(p)
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen events parsed", "events", all, "state", p.state, "acc", p.acc.String())
	}

	return all
}

// we use some internal event types in order to communicate between `Add` and
// `eat`. We do this to support interleaving content and parallel tool calls in
// the parser, even though qwen3-coder isn't supposed to do this. Our API
// doesn't currently support models outputting multiple messages in a turn, so
// we wouldn't be able to represent it yet, but there's no reason to prevent the
// parser from supporting it, especially for future models if they end up using
// a similar format.
type qwenEvent interface {
	isQwenEvent()
}

type qwenEventRawToolCall struct {
	raw string
}

type qwenEventContent struct {
	content string
}

func (qwenEventContent) isQwenEvent()     {}
func (qwenEventRawToolCall) isQwenEvent() {}

// eat consumes the parser's buffer, and returns a list of any unambiguous
// events from the current parser state. If the parser transitions to another
// state, it may have additional events to emit on the next call, which is what
// the second return value indicates
func eat(p *Qwen3CoderParser) ([]qwenEvent, bool) {
	var events []qwenEvent

	switch p.state {
	case qwenParserState_LookingForToolStart:
		if strings.Contains(p.acc.String(), toolOpenTag) {
			// we found a full tool open tag, so we can emit the content before the
			// tag, being sure to trim any trailing whitespace
			split := strings.SplitN(p.acc.String(), toolOpenTag, 2)
			before := split[0]
			before = strings.TrimRightFunc(before, unicode.IsSpace)
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			after := split[1]
			p.acc.Reset()
			p.acc.WriteString(after)
			p.state = qwenParserState_CollectingToolContent
			p.toolScan, p.parameter = 0, false
			return events, true
		} else if overlap := overlap(p.acc.String(), toolOpenTag); overlap > 0 {
			// we found a partial tool open tag, so we can emit the unambiguous part,
			// which is the (trailing-whitespace trimmed) content before the partial
			// tool open tag
			beforePartialTag := p.acc.String()[:len(p.acc.String())-overlap]
			trailingWhitespaceLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingWhitespaceLen
			unambiguous := p.acc.String()[:ambiguousStart]
			ambiguous := p.acc.String()[ambiguousStart:]
			p.acc.Reset()
			p.acc.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, qwenEventContent{content: unambiguous})
			}
			return events, false
		} else {
			// we found content that is entirely not a tool call. We should withhold
			// any trailing whitespace in case this is the end of the content
			whitespaceLen := trailingWhitespaceLen(p.acc.String())
			ambiguousStart := len(p.acc.String()) - whitespaceLen
			unambiguous := p.acc.String()[:ambiguousStart]
			ambiguous := p.acc.String()[ambiguousStart:]
			p.acc.Reset()
			p.acc.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, qwenEventContent{content: unambiguous})
			}
			return events, false
		}
	case qwenParserState_CollectingToolContent:
		var end int
		if p.constrainedToolCalls {
			end = p.toolEnd()
		} else {
			end = strings.Index(p.acc.String(), toolCloseTag)
		}
		if end == 0 && !p.constrainedToolCalls {
			slog.Warn("qwen tool call closing tag found but no content before it")
		}
		if end < 0 {
			return events, false
		}
		raw := p.acc.String()
		after := strings.TrimLeftFunc(raw[end+len(toolCloseTag):], unicode.IsSpace)
		p.acc.Reset()
		p.acc.WriteString(after)
		p.state = qwenParserState_LookingForToolStart
		return []qwenEvent{qwenEventRawToolCall{raw: raw[:end]}}, true
	default:
		panic("unreachable")
	}
}

// toolEnd scans each chunk once, retaining an incomplete tag across chunks.
// Inside a parameter only its own closing tag has syntactic meaning.
func (p *Qwen3CoderParser) toolEnd() int {
	raw := p.acc.String()
	for p.toolScan < len(raw) {
		rest := raw[p.toolScan:]
		if p.parameter {
			i := strings.Index(rest, qwenParameterClose)
			if i < 0 {
				p.toolScan = len(raw) - overlap(rest, qwenParameterClose)
				return -1
			}
			p.toolScan += i + len(qwenParameterClose)
			p.parameter = false
			continue
		}
		i := strings.IndexByte(rest, '<')
		if i < 0 {
			p.toolScan = len(raw)
			return -1
		}
		p.toolScan += i
		rest = raw[p.toolScan:]
		switch {
		case strings.HasPrefix(rest, toolCloseTag):
			return p.toolScan
		case strings.HasPrefix(rest, qwenParameterOpen):
			n := strings.IndexByte(rest, '>')
			if n < 0 {
				return -1
			}
			p.toolScan += n + 1
			p.parameter = true
		case strings.HasPrefix(toolCloseTag, rest), strings.HasPrefix(qwenParameterOpen, rest):
			return -1
		default:
			p.toolScan++
		}
	}
	return -1
}

// parseConstrainedToolCall reads Qwen's XML-like call syntax without decoding parameter
// values as XML. A value can contain arbitrary text up to </parameter>.
func (p *Qwen3CoderParser) parseConstrainedToolCall(raw qwenEventRawToolCall) (api.ToolCall, error) {
	name, rest, ok := qwenTagName(strings.TrimSpace(raw.raw), qwenFunctionOpen)
	if !ok {
		return api.ToolCall{}, fmt.Errorf("qwen: invalid function opening tag")
	}
	args := api.NewToolCallFunctionArguments()
	tool, _ := toolByName(p.tools, name)
	for {
		rest = strings.TrimSpace(rest)
		if rest == qwenFunctionClose {
			return api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: args}}, nil
		}

		key, body, ok := qwenTagName(rest, qwenParameterOpen)
		if !ok {
			return api.ToolCall{}, fmt.Errorf("qwen: expected a parameter or function close in %q", name)
		}
		value, tail, ok := strings.Cut(body, qwenParameterClose)
		if !ok {
			return api.ToolCall{}, fmt.Errorf("qwen: unterminated parameter %q", key)
		}
		var prop api.ToolProperty
		if tool != nil {
			prop, _ = tool.Function.Parameters.Properties.Get(key)
		}
		args.Set(key, parseQwenParameter(value, prop))
		rest = tail
	}
}

func qwenTagName(s, open string) (name, rest string, ok bool) {
	if tail, found := strings.CutPrefix(s, open); found {
		name, rest, ok = strings.Cut(tail, ">")
		return name, rest, ok && name != ""
	}
	return "", "", false
}

func qwenParameterTypes(prop api.ToolProperty) api.PropertyType {
	options := prop.AnyOf
	if len(options) == 0 && len(prop.Type) == 0 {
		options = qwenParameterOptions(prop, "oneOf")
	}
	if len(options) == 0 {
		return prop.Type
	}
	var types api.PropertyType
	for _, option := range options {
		types = append(types, option.Type...)
	}
	return types
}

func qwenParameterOptions(prop api.ToolProperty, keyword string) []api.ToolProperty {
	composite, ok := prop.Extra[keyword]
	if !ok {
		return nil
	}
	raw, err := json.Marshal(composite)
	if err != nil {
		return nil
	}
	var options []api.ToolProperty
	if json.Unmarshal(raw, &options) != nil {
		return nil
	}
	return options
}

func parseQwenParameter(value string, prop api.ToolProperty) any {
	value = trimQwenParameterFrame(value)
	if literal, ok := qwenParameterLiteral(value, prop); ok {
		return literal
	}
	types := qwenParameterTypes(prop)
	if len(types) == 1 && types[0] == "string" {
		if len(prop.Enum) > 0 {
			return strings.TrimSpace(value)
		}
		return value
	}
	if strings.TrimSpace(value) == "None" {
		for _, typ := range types {
			if typ == "null" {
				return nil
			}
		}
	}
	return parseConstrainedQwenValue(value, types)
}

func qwenParameterLiteral(value string, prop api.ToolProperty) (any, bool) {
	trimmed := strings.TrimSpace(value)
	matches := func(literal any) bool {
		if text, ok := literal.(string); ok {
			return text == value || text == trimmed
		}
		if literal == nil && trimmed == "None" {
			return true
		}
		raw, err := json.Marshal(literal)
		if err != nil {
			return false
		}
		if string(raw) == trimmed {
			return true
		}
		return equalQwenNumbers(string(raw), trimmed)
	}
	if literal, ok := prop.Extra["const"]; ok && matches(literal) {
		return literal, true
	}
	for _, literal := range prop.Enum {
		if matches(literal) {
			return literal, true
		}
	}
	for _, option := range prop.AnyOf {
		if literal, ok := qwenParameterLiteral(value, option); ok {
			return literal, true
		}
	}
	for _, key := range []string{"oneOf", "allOf"} {
		for _, option := range qwenParameterOptions(prop, key) {
			if literal, ok := qwenParameterLiteral(value, option); ok {
				return literal, true
			}
		}
	}
	return nil, false
}

// The grammar compiler may normalize a schema number's spelling. Compare
// exact values so function-mode fallback cannot round a different argument
// to the schema literal.
func equalQwenNumbers(literal, sampled string) bool {
	const maxLiteralBytes, maxExponent = 128, 1024
	if len(literal) > maxLiteralBytes || len(sampled) > maxLiteralBytes || !json.Valid([]byte(sampled)) {
		return false
	}
	for _, value := range []string{literal, sampled} {
		if i := strings.IndexAny(value, "eE"); i >= 0 {
			exponent, err := strconv.ParseInt(value[i+1:], 10, 16)
			if err != nil || exponent < -maxExponent || exponent > maxExponent {
				return false
			}
		}
	}
	want, ok := new(big.Rat).SetString(literal)
	if !ok {
		return false
	}
	got, ok := new(big.Rat).SetString(sampled)
	return ok && want.Cmp(got) == 0
}

type XMLFunctionCall struct {
	XMLName    xml.Name       `xml:"function"`
	Name       string         `xml:"name,attr"`
	Parameters []XMLParameter `xml:"parameter"`
}

type XMLParameter struct {
	Name  string `xml:"name,attr"`
	Value string `xml:",chardata"`
}

// parseToolCall parses a raw tool call string into an api.ToolCall.
// The raw string follows an xml-like format, here's an example:
//
// <function=get_current_temperature>
// <parameter=location>
// San Francisco
// </parameter>
// <parameter=unit>
// celsius
// </parameter>
// </function>
func parseToolCall(raw qwenEventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	toolCall := api.ToolCall{}

	xmlString := transformToXML(raw.raw)

	var functionCall XMLFunctionCall
	err := xml.Unmarshal([]byte(xmlString), &functionCall)
	if err != nil {
		return api.ToolCall{}, err
	}

	toolCall.Function = api.ToolCallFunction{
		Name: functionCall.Name,
	}

	// Find the matching tool to get parameter types
	var matchedTool *api.Tool
	for i := range tools {
		if tools[i].Function.Name == functionCall.Name {
			matchedTool = &tools[i]
			break
		}
	}

	toolCall.Function.Arguments = api.NewToolCallFunctionArguments()
	for _, parameter := range functionCall.Parameters {
		// Look up the parameter type if we found the tool
		var paramType api.PropertyType
		if matchedTool != nil && matchedTool.Function.Parameters.Properties != nil {
			if prop, ok := matchedTool.Function.Parameters.Properties.Get(parameter.Name); ok {
				// Handle anyOf by collecting all types from the union
				if len(prop.AnyOf) > 0 {
					for _, anyOfProp := range prop.AnyOf {
						paramType = append(paramType, anyOfProp.Type...)
					}
				} else {
					paramType = prop.Type
				}
			}
		}

		toolCall.Function.Arguments.Set(parameter.Name, parseValue(parameter.Value, paramType))
	}

	return toolCall, nil
}

// parseValue converts a raw string value to the appropriate type based on the parameter type specification.
//
// For union types (multiple types in PropertyType, which we support but doesn't
// seem as though the reference parser does type coercion with those types in
// mind) we use a type precedence approach:
// 1. null - checked first regardless of declared types (matches reference implementation)
// 2. boolean - only "true"/"false" are valid booleans
// 3. integer - must parse as a whole number
// 4. number - must parse as numeric (returns int if no decimal part)
// 5. array - must parse as valid JSON array
// 6. object - must parse as valid JSON object
// 7. string - always succeeds (least specific type)
//
// This precedence ensures we return the most specific type that successfully parses,
// following the principle of least surprise. For example, with PropertyType{"string", "number"},
// "123" becomes 123 (number), while "hello" becomes "hello" (string).
func parseValue(raw string, paramType api.PropertyType) any {
	// first remove a single leading newlines, and a single trailing newline (if
	// they exist). This follows the reference implementation
	raw = strings.TrimPrefix(raw, "\n")
	raw = strings.TrimSuffix(raw, "\n")
	return parseTypedToolValue(raw, paramType)
}

func parseTypedToolValue(raw string, paramType api.PropertyType) any {
	// Check for null first (case-insensitive) - this takes precedence over any type
	if strings.ToLower(raw) == "null" {
		return nil
	}

	// If no type is specified, default to string
	if len(paramType) == 0 {
		return raw
	}

	// Check if any of the specified types match, using type precedence
	// Order: boolean -> integer -> number -> array -> object -> string
	typeSet := make(map[string]bool)
	for _, t := range paramType {
		typeSet[t] = true
	}

	// Try boolean first (most restrictive)
	if typeSet["boolean"] {
		lower := strings.ToLower(raw)
		switch lower {
		case "true":
			return true
		case "false":
			return false
		}
		// If not a valid boolean but boolean is the only type, return false (matching reference)
		if len(paramType) == 1 {
			return false
		}
		// Otherwise try other types
	}

	// Try integer
	if typeSet["integer"] {
		if i, err := strconv.ParseInt(raw, 10, 64); err == nil {
			// Return as int if it fits in int32, otherwise int64
			if i >= math.MinInt32 && i <= math.MaxInt32 {
				return int(i)
			}
			return i
		}
		// If integer is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// Try number (float)
	if typeSet["number"] {
		if f, err := strconv.ParseFloat(raw, 64); err == nil {
			// If the number has no decimal part, return as int (matching reference)
			if f == math.Trunc(f) {
				i := int64(f)
				if i >= math.MinInt32 && i <= math.MaxInt32 {
					return int(i)
				}
				return i
			}
			return f
		}
		// If number is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// Try array
	if typeSet["array"] {
		var arr []any
		if err := json.Unmarshal([]byte(raw), &arr); err == nil {
			return arr
		}
		// If array is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// Try object
	if typeSet["object"] {
		var obj map[string]any
		if err := json.Unmarshal([]byte(raw), &obj); err == nil {
			return obj
		}
		// If object is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// String always succeeds (or if "string" is in the type set)
	if typeSet["string"] {
		return raw
	}

	// If we get here, none of the types matched and string wasn't an option
	// We return string as a fallback. The reference implementation will attempt
	// to parse the value as a python literal, but we purposefully don't support
	// that
	return raw
}

func trimQwenParameterFrame(raw string) string {
	return strings.TrimSuffix(strings.TrimPrefix(raw, "\n"), "\n")
}

func parseConstrainedQwenValue(raw string, types api.PropertyType) any {
	value := strings.TrimSpace(raw)
	parsed := parseTypedToolValue(value, types)
	switch parsed.(type) {
	case int, int64, float64:
		if slices.Contains(types, "integer") {
			if _, err := strconv.ParseInt(value, 10, 64); err == nil {
				return parsed
			}
		}
		exact, _ := decodeToolArgumentValue([]byte(value))
		if number, ok := exact.(json.Number); ok {
			return number
		}
		if number, err := strconv.ParseFloat(value, 64); err == nil && (math.IsNaN(number) || math.IsInf(number, 0)) {
			return raw
		}
	case []any, map[string]any:
		if exact, err := decodeToolArgumentValue([]byte(value)); err == nil {
			return exact
		}
	case string:
		// A valid JSON number or container can exceed float64 even
		// though the matcher permits it.
		if len(types) == 0 {
			return raw
		}
		exact, _ := decodeToolArgumentValue([]byte(value))
		switch v := exact.(type) {
		case json.Number:
			if slices.Contains(types, "number") || slices.Contains(types, "integer") && !strings.ContainsAny(value, ".eE") {
				return v
			}
		case []any:
			if slices.Contains(types, "array") {
				return v
			}
		case map[string]any:
			if slices.Contains(types, "object") {
				return v
			}
		}
		return raw
	}
	return parsed
}

var (
	qwenTagRegex    = regexp.MustCompile(`<(\w+)=([^>]+)>`)
	qwenXMLTagRegex = regexp.MustCompile(`</?(?:function|parameter)(?:\s+name="[^"]*")?>`)
)

// transformToXML transforms a raw qwen tool call with xml-like tags into valid
// xml so that it can be parsed by any xml parser
func transformToXML(raw string) string {
	// take the form `<tag=abc>` and transform it to `<tag name="abc">`, taking
	// care to properly escape the string that becomes the attribute value
	transformed := qwenTagRegex.ReplaceAllStringFunc(raw, func(match string) string {
		groups := qwenTagRegex.FindStringSubmatch(match)
		tag := groups[1]
		var escapedValue strings.Builder
		_ = xml.EscapeText(&escapedValue, []byte(groups[2])) // error is always nil for strings.Builder
		return fmt.Sprintf(`<%s name="%s">`, tag, escapedValue.String())
	})

	// Walk the resulting string, escaping any character data that sits between the
	// xml tags we just emitted
	var out strings.Builder
	lastIdx := 0
	parameterDepth := 0
	for _, loc := range qwenXMLTagRegex.FindAllStringIndex(transformed, -1) {
		if loc[0] > lastIdx {
			escapeTextNode(&out, transformed[lastIdx:loc[0]])
		}
		tag := transformed[loc[0]:loc[1]]
		switch {
		case strings.HasPrefix(tag, "<parameter"):
			parameterDepth++
		case tag == "</parameter>" && parameterDepth > 0:
			parameterDepth--
		}
		// Only a function-level close ends the call. A parameter can contain
		// this literal text, but still needs its own closing tag.
		if tag == "</function>" && parameterDepth > 0 {
			escapeTextNode(&out, tag)
		} else {
			out.WriteString(tag)
		}
		lastIdx = loc[1]
	}
	if lastIdx < len(transformed) {
		escapeTextNode(&out, transformed[lastIdx:])
	}

	return out.String()
}

// escapeTextNode escapes XML character data without altering other characters
// like newlines or tabs (which is why we don't use xml.EscapeText for this)
func escapeTextNode(sb *strings.Builder, s string) {
	for _, r := range s {
		switch r {
		case '&':
			sb.WriteString("&amp;")
		case '<':
			sb.WriteString("&lt;")
		case '>':
			sb.WriteString("&gt;")
		default:
			sb.WriteRune(r)
		}
	}
}
