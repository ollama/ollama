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

	// qwen3-coder sometimes omits the <tool_call> opener, most often when it
	// writes a sentence before the call, but still emits the rest of the call
	// (and usually the </tool_call> closer). A bare <function=name> is treated
	// as the start of a tool call when name is one of the declared tools.
	implicitToolOpenTag  = "<function="
	implicitToolCloseTag = "</function>"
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
	// implicit is true while collecting a tool call that started with a bare
	// <function= instead of <tool_call>. implicitSpace holds the whitespace
	// trimmed before it, which is restored if it turns out to be plain text.
	implicit      bool
	implicitSpace string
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
	p.implicit = false
	p.implicitSpace = ""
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
			if p.implicit {
				events = append(events, finishImplicitToolCall(p.implicitSpace, p.acc.String())...)
			} else {
				events = append(events, qwenEventContent{content: toolOpenTag + p.acc.String()})
			}
		}
		p.acc.Reset()
		p.state = qwenParserState_LookingForToolStart
		p.implicit = false
		p.implicitSpace = ""
	}

	var toolCalls []api.ToolCall
	var sb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			toolCall, err := parseToolCall(event, p.tools)
			if err != nil && event.implicit {
				// the model may simply have written "<function=" as text, so an
				// implicit tool call that doesn't parse is returned as content
				slog.Debug("qwen implicit tool call parsing failed, returning as content", "error", err)
				sb.WriteString(event.fallback)
				continue
			}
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
	// implicit is set when the call started with a bare <function= (no
	// <tool_call>); fallback is then the original text, returned as content if
	// the call doesn't parse
	implicit bool
	fallback string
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
		openIdx := strings.Index(acc, toolOpenTag)
		implicitIdx := -1
		if len(p.tools) > 0 {
			implicitIdx = strings.Index(acc, implicitToolOpenTag)
		}
		if implicitIdx >= 0 && (openIdx < 0 || implicitIdx < openIdx) {
			nameStart := implicitIdx + len(implicitToolOpenTag)
			name, complete := implicitToolName(acc[nameStart:])
			if !complete {
				// the function name hasn't been fully streamed yet: emit what comes
				// before the tag (trailing whitespace withheld) and wait for the rest
				beforeTag := acc[:implicitIdx]
				unambiguous := beforeTag[:len(beforeTag)-trailingWhitespaceLen(beforeTag)]
				p.acc.Reset()
				p.acc.WriteString(acc[len(unambiguous):])
				if len(unambiguous) > 0 {
					events = append(events, qwenEventContent{content: unambiguous})
				}
				return events, false
			}
			if !p.hasTool(name) {
				// not one of the declared tools, so this is ordinary text (for
				// example a code sample). Emit it through the tag and keep scanning
				p.acc.Reset()
				p.acc.WriteString(acc[nameStart:])
				events = append(events, qwenEventContent{content: acc[:nameStart]})
				return events, true
			}
			// a bare <function=name> for a declared tool, before any <tool_call>:
			// an implicit tool call. Emit the content before it and keep the
			// <function= tag, since it is part of the call itself
			before := strings.TrimRightFunc(acc[:implicitIdx], unicode.IsSpace)
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			p.acc.Reset()
			p.acc.WriteString(acc[implicitIdx:])
			p.state = qwenParserState_CollectingToolContent
			p.implicit = true
			p.implicitSpace = acc[len(before):implicitIdx]
			return events, true
		}
		if openIdx >= 0 {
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
		} else if overlap := p.toolStartOverlap(acc); overlap > 0 {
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
			event := qwenEventRawToolCall{
				raw:         before,
				spaceBefore: p.callSpace,
				spaceAfter:  split[1][:len(split[1])-len(after)],
			}
			if p.implicit {
				event.implicit = true
				event.fallback = p.implicitSpace + before + toolCloseTag + event.spaceAfter
			}
			events = append(events, event)
			p.state = qwenParserState_LookingForToolStart
			p.implicit = false
			p.implicitSpace = ""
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

// toolStartOverlap returns how many bytes at the end of s could be the start of
// a tool call opener that hasn't been fully streamed yet
func (p *Qwen3CoderParser) toolStartOverlap(s string) int {
	n := overlap(s, toolOpenTag)
	if len(p.tools) > 0 {
		n = max(n, overlap(s, implicitToolOpenTag))
	}
	return n
}

// maxImplicitToolNameLen bounds how far ahead we wait for the '>' that ends an
// implicit opener's function name, so text that merely contains "<function="
// is not held back indefinitely
const maxImplicitToolNameLen = 256

// implicitToolName reads the function name that follows a bare <function=.
// complete is false while the name may still be streaming in. A line break or
// another '<' before the closing '>' means this isn't a tag, which is reported
// as a complete, empty name.
func implicitToolName(rest string) (name string, complete bool) {
	end := strings.IndexAny(rest, ">\n<")
	switch {
	case end < 0 && len(rest) <= maxImplicitToolNameLen:
		return "", false
	case end < 0 || rest[end] != '>':
		return "", true
	}
	return strings.TrimSpace(rest[:end]), true
}

// hasTool reports whether name is one of the tools declared in the request
func (p *Qwen3CoderParser) hasTool(name string) bool {
	if name == "" {
		return false
	}
	for _, tool := range p.tools {
		if tool.Function.Name == name {
			return true
		}
	}
	return false
}

// finishImplicitToolCall handles an implicit tool call that was still open when
// generation ended, i.e. the model also left out </tool_call>. If the function
// block is complete it becomes a tool call, and anything after it is content.
// Otherwise everything is returned as content, unchanged.
func finishImplicitToolCall(space, acc string) []qwenEvent {
	end := strings.Index(acc, implicitToolCloseTag)
	if end < 0 {
		return []qwenEvent{qwenEventContent{content: space + acc}}
	}
	end += len(implicitToolCloseTag)
	raw := acc[:end]
	events := []qwenEvent{qwenEventRawToolCall{raw: raw, implicit: true, fallback: space + raw}}
	if after := strings.TrimSpace(acc[end:]); after != "" {
		events = append(events, qwenEventContent{content: after})
	}
	return events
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
