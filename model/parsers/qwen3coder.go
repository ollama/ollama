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
	toolOpenTag  = "<tool_call>"
	toolCloseTag = "</tool_call>"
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
			toolCall, err := parseToolCall(event, p.tools)
			if err != nil {
				// Returning the error here fails the request, and the caller has
				// nothing to fail towards: a turn can already have run commands
				// before the malformed call arrived, so there is no safe automatic
				// retry, and the user is left pressing Retry by hand
				// (mann1x/cline#54). The block is the model's own output, so hand it
				// back as content, exactly as the model wrote it (whitespace the
				// parser trimmed included) -- the model then sees what it emitted
				// and can correct itself on the next turn, which is what the manual
				// retry was achieving anyway. This holds with tools too.
				slog.Warn("qwen tool call parsing failed; returning it as content", "error", err)
				sb.WriteString(event.spaceBefore + toolOpenTag + event.raw + toolCloseTag + event.spaceAfter)
				continue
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
		if strings.Contains(p.acc.String(), toolOpenTag) {
			// we found a full tool open tag, so we can emit the content before the
			// tag, being sure to trim any trailing whitespace
			split := strings.SplitN(p.acc.String(), toolOpenTag, 2)
			before := split[0]
			before = strings.TrimRightFunc(before, unicode.IsSpace)
			p.callSpace = split[0][len(before):]
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			after := split[1]
			p.acc.Reset()
			p.acc.WriteString(after)
			p.state = qwenParserState_CollectingToolContent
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
		repaired, ok := repairToolCallXML(xmlString)
		if !ok {
			return api.ToolCall{}, err
		}
		if repairErr := xml.Unmarshal([]byte(repaired), &functionCall); repairErr != nil {
			// Report what the model actually produced, not what the repair made
			// of it -- the first error is the one that describes the defect.
			return api.ToolCall{}, err
		}
		slog.Warn("qwen tool call was missing closing tags; recovered", "error", err)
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
	// Only `function` and `parameter` are tags in this format, opening with a
	// value and closing bare. Matching any `<word=value>` rewrote text that
	// merely looked like a tag, and parameter values are full of it:
	// `if (a<b=c>d)` came out as `if (a<b name="c">d)`, silently, in the command
	// a tool was about to run.
	qwenTagRegex = regexp.MustCompile(`</?(function|parameter)(=[^>]*)?>`)

	qwenFunctionOpenRegex  = regexp.MustCompile(`<function\b[^>]*>`)
	qwenParameterOpenRegex = regexp.MustCompile(`<parameter\b[^>]*>`)
)

// repairToolCallXML closes tags the model left open, so that a dropped closing
// tag costs a warning rather than the whole request.
//
// Under long context the model stops emitting `</parameter>`. Measured on a
// single agent session (2026-08-21), the same model produced both shapes: a
// value running into the next tag ("element <parameter> closed by </function>")
// and a block that closes nothing at all ("unexpected EOF"). Either one fails
// `Unmarshal`, and the error travels all the way out as a failed request.
//
// The repair is possible because parameters do not nest: a value ends where the
// next tag begins whether or not the model said so. Doing it as a textual
// repair and re-parsing keeps escaping and attribute decoding in the one place
// that already does them, rather than growing a second half-parser here.
//
// Reports false when there is nothing to repair towards -- without a
// `<function>` header there is no name, and a call with no name cannot be
// dispatched to a tool.
func repairToolCallXML(xmlString string) (string, bool) {
	header := qwenFunctionOpenRegex.FindStringIndex(xmlString)
	if header == nil {
		return "", false
	}

	var repaired strings.Builder
	repaired.WriteString(xmlString[:header[1]])

	body := xmlString[header[1]:]
	opens := qwenParameterOpenRegex.FindAllStringIndex(body, -1)
	cursor := 0
	for i, open := range opens {
		// Anything between the previous parameter and this one is text the model
		// put outside a parameter; it is not ours to interpret, so it is copied
		// through untouched.
		repaired.WriteString(body[cursor:open[1]])

		// The value ends at the first of: its own closing tag, the next
		// parameter's opening tag, the function's closing tag, or the end of the
		// block. Only the first of those is the model closing the tag itself.
		end := len(body)
		if i+1 < len(opens) {
			end = opens[i+1][0]
		}
		value := body[open[1]:end]
		terminated := false
		for _, terminator := range []string{"</parameter>", "</function>"} {
			if idx := strings.Index(value, terminator); idx >= 0 {
				terminated = true
				value = value[:idx]
				end = open[1] + idx
				// The model's own `</parameter>` is consumed here and re-emitted
				// below, so that a closed and an unclosed parameter leave the
				// cursor in the same place; `</function>` is left for the tail.
				if terminator == "</parameter>" {
					end += len(terminator)
				}
				break
			}
		}
		// A parameter with nothing in it but whitespace before the next one opens
		// is not one the model forgot to close: it is a parameter holding
		// parameters, an array of objects in a format with no way to say so
		// (upstream's #18563 follow-up, an `edits` list of oldText/newText).
		// Reading it as two siblings sent `edit{edits:"", oldText, newText}`, a
		// call with the right name and the wrong arguments, so it is not repaired.
		if !terminated && i+1 < len(opens) && strings.TrimSpace(value) == "" {
			return "", false
		}
		repaired.WriteString(value)
		repaired.WriteString("</parameter>")
		cursor = end
	}

	rest := body[cursor:]
	repaired.WriteString(rest)
	if !strings.Contains(rest, "</function>") {
		repaired.WriteString("</function>")
	}

	return repaired.String(), true
}

// transformToXML transforms a raw qwen tool call with xml-like tags into valid
// xml so that it can be parsed by any xml parser
//
// Only `<function…>` and `<parameter…>` are markup here. Rewriting every
// `<word=value>` in the block reached into parameter values, which are character
// data and are allowed to look like markup: `if (a<b=c>d)` arrived at the tool
// as `if (a<b name="c">d)`, a changed command with nothing said about it.
//
// A `<parameter=…>` inside an open parameter is left structural on purpose. It
// is ambiguous -- either the model forgot `</parameter>` or the value mentions a
// tag -- and the first is what models actually do under long context, so reading
// it as a new parameter recovers the call instead of swallowing it into the
// previous value.
func transformToXML(raw string) string {
	var out strings.Builder

	lastIdx := 0
	// Whether a parameter is open, for the one tag whose meaning depends on it.
	inParameter := false
	for _, loc := range qwenTagRegex.FindAllStringSubmatchIndex(raw, -1) {
		match := raw[loc[0]:loc[1]]
		closing := strings.HasPrefix(match, "</")
		name := raw[loc[2]:loc[3]]

		// An opening tag without a value (`<function>`) is not this format and
		// never was, so it stays character data.
		if !closing && loc[4] < 0 {
			continue
		}

		// A `</function>` inside an open parameter is the value's text when the
		// parameter is still closed after it (upstream #19228: `text =
		// "</function>"`). With no `</parameter>` before the next parameter or
		// the end, the model dropped the closing tag instead, and this is the
		// call's end, which repairToolCallXML needs to see to recover it.
		if closing && name == "function" && inParameter && parameterClosedLater(raw[loc[1]:]) {
			continue
		}

		if loc[0] > lastIdx {
			escapeTextNode(&out, raw[lastIdx:loc[0]])
		}
		if closing {
			out.WriteString(match)
		} else {
			// `<tag=abc>` becomes `<tag name="abc">`, escaping the string that
			// becomes the attribute value.
			var escapedValue strings.Builder
			_ = xml.EscapeText(&escapedValue, []byte(raw[loc[4]+1:loc[5]])) // error is always nil for strings.Builder
			fmt.Fprintf(&out, `<%s name="%s">`, name, escapedValue.String())
		}
		// A new parameter while one is open implicitly closes it (see above), so
		// this is a flag, not a depth.
		if name == "parameter" {
			inParameter = !closing
		} else if closing {
			inParameter = false
		}
		lastIdx = loc[1]
	}
	if lastIdx < len(raw) {
		escapeTextNode(&out, raw[lastIdx:])
	}

	return out.String()
}

// parameterClosedLater reports whether the open parameter's `</parameter>`
// comes in rest before the next `<parameter=` does.
func parameterClosedLater(rest string) bool {
	closeIdx := strings.Index(rest, "</parameter>")
	if closeIdx < 0 {
		return false
	}
	next := qwenParameterOpenRegex.FindStringIndex(rest)
	return next == nil || closeIdx < next[0]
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
