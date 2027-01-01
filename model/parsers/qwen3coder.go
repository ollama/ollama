package parsers

import (
	"context"
	"encoding/xml"
	"fmt"
	"log/slog"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/logutil"
)

type qwenParserState int

const (
	toolOpenTag        = "<tool_call>"
	toolCloseTag       = "</tool_call>"
	functionOpenPrefix = "<function="
)

const (
	qwenParserState_LookingForToolStart qwenParserState = iota
	qwenParserState_CollectingToolContent
)

type Qwen3CoderParser struct {
	state     qwenParserState
	acc       strings.Builder
	tools     []api.Tool
	callIndex int
	// callSpace is the whitespace trimmed before the call being collected.
	callSpace string
	// implicitCall is set when the call being collected started at a
	// `<function=NAME>` tag without a preceding `<tool_call>` tag.
	implicitCall bool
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
	return tools // Qwen doesn't modify tools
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
			if p.implicitCall {
				// An implicit call has no <tool_call> opener to collect; at end
				// of output the buffered function markup is the raw call itself.
				events = append(events, qwenEventRawToolCall{
					raw:         p.acc.String(),
					spaceBefore: p.callSpace,
				})
			} else {
				events = append(events, qwenEventContent{content: toolOpenTag + p.acc.String()})
			}
		}
		p.acc.Reset()
		p.state = qwenParserState_LookingForToolStart
		p.implicitCall = false
	}

	var toolCalls []api.ToolCall
	var sb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			toolCall, err := parseToolCall(event, p.tools)
			if err != nil {
				// A request without tools asked for text, so a call we can't
				// parse (such as a fine-tune's JSON call) goes back exactly as
				// the model wrote it. With tools, a client could mistake that
				// text for the final answer, so it stays an error.
				if len(p.tools) == 0 {
					slog.Debug("qwen tool call not parsed, returning it as content", "error", err)
					sb.WriteString(event.spaceBefore + toolOpenTag + event.raw + toolCloseTag + event.spaceAfter)
					continue
				}
				slog.Warn("qwen tool call parsing failed", "error", err)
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
	// the whitespace trimmed around the call's tags
	spaceBefore, spaceAfter string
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
		acc := p.acc.String()
		if idx, explicit := p.findToolCallStart(acc); idx >= 0 {
			// We found a tool call opener: emit any content before it, being
			// sure to trim trailing whitespace into callSpace.
			before := acc[:idx]
			trimmed := strings.TrimRightFunc(before, unicode.IsSpace)
			p.callSpace = before[len(trimmed):]
			if len(trimmed) > 0 {
				events = append(events, qwenEventContent{content: trimmed})
			}
			p.acc.Reset()
			if explicit {
				p.acc.WriteString(acc[idx+len(toolOpenTag):])
				p.implicitCall = false
			} else {
				// Keep the <function=NAME> tag as the start of the raw call.
				p.acc.WriteString(acc[idx:])
				p.implicitCall = true
			}
			p.state = qwenParserState_CollectingToolContent
			return events, true
		}

		// We found no complete opener. Withhold any buffered suffix that could
		// still become one, plus the whitespace that would be trimmed before it,
		// and emit everything before that.
		ambiguousStart := p.pendingToolStart(acc)
		if ambiguousStart < 0 {
			ambiguousStart = len(acc)
		}
		ambiguousStart -= trailingWhitespaceLen(acc[:ambiguousStart])
		unambiguous := acc[:ambiguousStart]
		ambiguous := acc[ambiguousStart:]
		p.acc.Reset()
		p.acc.WriteString(ambiguous)
		if len(unambiguous) > 0 {
			events = append(events, qwenEventContent{content: unambiguous})
		}
		return events, false
	case qwenParserState_CollectingToolContent:
		if strings.Contains(p.acc.String(), toolCloseTag) {
			split := strings.SplitN(p.acc.String(), toolCloseTag, 2)
			before := split[0]
			if len(before) == 0 {
				slog.Warn("qwen tool call closing tag found but no content before it")
			}
			// remove any whitespace between the tool call and any content after it
			after := strings.TrimLeftFunc(split[1], unicode.IsSpace)
			p.acc.Reset()
			p.acc.WriteString(after)
			events = append(events, qwenEventRawToolCall{
				raw:         before,
				spaceBefore: p.callSpace,
				spaceAfter:  split[1][:len(split[1])-len(after)],
			})
			p.state = qwenParserState_LookingForToolStart
			p.implicitCall = false
			return events, true
		} else {
			// note that we don't need to check the overlap here because we only plan
			// on parsing the tool call once we see the full closing tag. We don't
			// stream back the unparsed tool content, so there's no need to be eager
			// here
			return events, false
		}
	default:
		panic("unreachable")
	}
}

// hasTool reports whether name is one of the tools registered for the request.
func (p *Qwen3CoderParser) hasTool(name string) bool {
	for _, t := range p.tools {
		if t.Function.Name == name {
			return true
		}
	}
	return false
}

// hasToolNamePrefix reports whether any registered tool name starts with prefix.
// It is used to decide whether a partial <function=...> tag might still become
// a call to one of the request's tools.
func (p *Qwen3CoderParser) hasToolNamePrefix(prefix string) bool {
	for _, t := range p.tools {
		if strings.HasPrefix(t.Function.Name, prefix) {
			return true
		}
	}
	return false
}

// findToolCallStart returns the index of the earliest complete tool call opener
// in s. An opener is either the explicit <tool_call> tag or, when tools are
// registered, a <function=NAME> tag naming one of those tools (the opening
// <tool_call> tag is sometimes omitted by the model). explicit reports which
// form was found.
func (p *Qwen3CoderParser) findToolCallStart(s string) (idx int, explicit bool) {
	nextGT := -1
	for i := 0; i < len(s); {
		rel := strings.IndexByte(s[i:], '<')
		if rel < 0 {
			break
		}
		i += rel
		rest := s[i:]

		if strings.HasPrefix(rest, toolOpenTag) {
			return i, true
		}

		if len(p.tools) > 0 && strings.HasPrefix(rest, functionOpenPrefix) {
			nameStart := i + len(functionOpenPrefix)
			if nextGT < nameStart {
				relGT := strings.IndexByte(s[nameStart:], '>')
				if relGT < 0 {
					// No closing '>' remains, so no opener can complete.
					break
				}
				nextGT = nameStart + relGT
			}
			if p.hasTool(s[nameStart:nextGT]) {
				return i, false
			}
		}
		i++
	}
	return -1, false
}

// pendingToolStart returns the index of a buffered suffix that could still
// become a tool call opener as more input arrives, or -1 if the buffer does not
// end in a possible opener.
func (p *Qwen3CoderParser) pendingToolStart(s string) int {
	pending := -1

	if len(p.tools) > 0 {
		for i := 0; i < len(s); {
			rel := strings.IndexByte(s[i:], '<')
			if rel < 0 {
				break
			}
			i += rel
			rest := s[i:]

			if strings.HasPrefix(functionOpenPrefix, rest) {
				// s ends in a partial literal prefix of "<function=".
				pending = i
				break
			}
			if strings.HasPrefix(rest, functionOpenPrefix) {
				name := rest[len(functionOpenPrefix):]
				if !strings.ContainsRune(name, '>') && p.hasToolNamePrefix(name) {
					pending = i
					break
				}
			}
			i++
		}
	}

	if overlapLen := overlap(s, toolOpenTag); overlapLen > 0 {
		explicitStart := len(s) - overlapLen
		if pending < 0 || explicitStart < pending {
			pending = explicitStart
		}
	}
	return pending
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

// parseFiniteFloat leaves out NaN and infinity, which JSON can't represent.
func parseFiniteFloat(s string) (float64, bool) {
	f, err := strconv.ParseFloat(s, 64)
	return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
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

	// Try integer. Large whole numbers are exact this way, but not as floats.
	if typeSet["integer"] || typeSet["number"] {
		if i, err := strconv.ParseInt(raw, 10, 64); err == nil {
			// Return as int if it fits in int32, otherwise int64
			if i >= math.MinInt32 && i <= math.MaxInt32 {
				return int(i)
			}
			return i
		}
		// If integer is the only type and parsing failed, fall back to string
		if typeSet["integer"] && len(paramType) == 1 {
			return raw
		}
	}

	// Try number (float)
	if typeSet["number"] {
		if f, ok := parseFiniteFloat(raw); ok {
			// If the number has no decimal part, return as int (matching reference)
			if f == math.Trunc(f) && f >= math.MinInt64 && f < 1<<63 {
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
		if err := toolargs.Unmarshal([]byte(raw), &arr); err == nil {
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
		if err := toolargs.Unmarshal([]byte(raw), &obj); err == nil {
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
