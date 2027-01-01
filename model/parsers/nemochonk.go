package parsers

import (
	"encoding/json"
	"errors"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// NemoChonkParser parses NemoChonk (Mistral 5) output: Mistral's [THINK] and
// [TOOL_CALLS]name[ARGS]{...} markup. The model always reasons, opening its
// own [THINK] block, so parsing starts in content and follows the model's tags.
type NemoChonkParser struct {
	state      nemoChonkState
	buffer     string
	toolJSON   toolJSONBuffer
	tools      []api.Tool
	callIndex  int
	toolName   string
	structured bool
	// afterThink drops whitespace between [/THINK] and the answer, however
	// the stream splits it.
	afterThink bool
}

type nemoChonkState int

const (
	nemoChonkContent nemoChonkState = iota
	nemoChonkThinking
	nemoChonkToolName
	nemoChonkToolArgs
	// nemoChonkJSON is a structured answer: the grammar owns its end, so tag
	// spellings inside JSON strings stay content.
	nemoChonkJSON
)

func (*NemoChonkParser) HasToolSupport() bool     { return true }
func (*NemoChonkParser) HasThinkingSupport() bool { return true }

func (p *NemoChonkParser) Init(tools []api.Tool, _ *api.Message, _ *api.ThinkValue) []api.Tool {
	*p = NemoChonkParser{tools: tools}
	return tools
}

func (*NemoChonkParser) PreservedTokens() []string {
	return []string{ministralThinkTag, ministralThinkEndTag, ministralToolCallsTag, ministralArgsTag}
}

func (p *NemoChonkParser) ThinkingClose() []string {
	if p.state == nemoChonkThinking {
		return []string{ministralThinkEndTag}
	}
	return nil
}

// StructuredOutputFrames lets the grammar allow one reasoning block before the
// JSON answer, which follows [/THINK] with no opener of its own.
func (p *NemoChonkParser) StructuredOutputFrames(string) *model.StructuredOutputFrames {
	p.structured = true
	return &model.StructuredOutputFrames{
		ThinkingOpen:     ministralThinkTag,
		ThinkingClose:    ministralThinkEndTag,
		ThinkingExcludes: []string{ministralThinkEndTag},
	}
}

func (p *NemoChonkParser) Add(s string, done bool) (string, string, []api.ToolCall, error) {
	if p.state == nemoChonkToolArgs {
		p.buffer = p.toolJSON.append(p.buffer, s)
	} else {
		p.buffer += s
	}
	var content, thinking strings.Builder
	var calls []api.ToolCall
	for len(p.buffer) > 0 {
		switch p.state {
		case nemoChonkJSON:
			content.WriteString(p.buffer)
			p.buffer = ""

		case nemoChonkContent:
			if p.afterThink {
				p.buffer = strings.TrimLeftFunc(p.buffer, unicode.IsSpace)
				if p.buffer == "" {
					continue
				}
				p.afterThink = false
			}
			if p.structured {
				// Only a reasoning block may precede the JSON answer.
				trimmed := strings.TrimLeftFunc(p.buffer, unicode.IsSpace)
				switch {
				case strings.HasPrefix(trimmed, ministralThinkTag):
					p.buffer = trimmed[len(ministralThinkTag):]
					p.state = nemoChonkThinking
				case trimmed == "" || (strings.HasPrefix(ministralThinkTag, trimmed) && !done):
					return content.String(), thinking.String(), p.number(calls), nil
				default:
					p.state = nemoChonkJSON
				}
				continue
			}
			// Follow whichever tag opens first. Without tools, tool-call
			// markup is plain text.
			think, tool := strings.Index(p.buffer, ministralThinkTag), -1
			if len(p.tools) > 0 {
				tool = strings.Index(p.buffer, ministralToolCallsTag)
			}
			if think >= 0 || tool >= 0 {
				at, tag, next := think, ministralThinkTag, nemoChonkThinking
				if think < 0 || (tool >= 0 && tool < think) {
					at, tag, next = tool, ministralToolCallsTag, nemoChonkToolName
				}
				content.WriteString(strings.TrimRightFunc(p.buffer[:at], unicode.IsSpace))
				p.buffer = p.buffer[at+len(tag):]
				p.state = next
				continue
			}
			// Withhold a possible partial tag and trailing whitespace until more arrives.
			keep := overlap(p.buffer, ministralThinkTag)
			if len(p.tools) > 0 {
				keep = max(keep, overlap(p.buffer, ministralToolCallsTag))
			}
			emit := p.buffer[:len(p.buffer)-keep]
			emit = emit[:len(emit)-trailingWhitespaceLen(emit)]
			if done {
				emit = strings.TrimRightFunc(p.buffer, unicode.IsSpace)
			}
			content.WriteString(emit)
			p.buffer = p.buffer[len(emit):]
			if done {
				p.buffer = ""
			}
			return content.String(), thinking.String(), p.number(calls), nil

		case nemoChonkThinking:
			if end := strings.Index(p.buffer, ministralThinkEndTag); end >= 0 {
				thinking.WriteString(p.buffer[:end])
				p.buffer = p.buffer[end+len(ministralThinkEndTag):]
				p.state = nemoChonkContent
				p.afterThink = true
				continue
			}
			keep := overlap(p.buffer, ministralThinkEndTag)
			if done {
				keep = 0
			}
			thinking.WriteString(p.buffer[:len(p.buffer)-keep])
			p.buffer = p.buffer[len(p.buffer)-keep:]
			return content.String(), thinking.String(), p.number(calls), nil

		case nemoChonkToolName:
			end := strings.Index(p.buffer, ministralArgsTag)
			if end < 0 {
				return content.String(), thinking.String(), p.number(calls), p.unfinished(done)
			}
			p.toolName = p.buffer[:end]
			p.buffer = p.buffer[end+len(ministralArgsTag):]
			p.state = nemoChonkToolArgs

		case nemoChonkToolArgs:
			end := p.toolJSON.findEnd(p.buffer)
			if end < 0 {
				return content.String(), thinking.String(), p.number(calls), p.unfinished(done)
			}
			tool, err := toolByName(p.tools, p.toolName)
			if err != nil {
				return content.String(), thinking.String(), p.number(calls), err
			}
			var args api.ToolCallFunctionArguments
			if err := json.Unmarshal([]byte(p.buffer[:end+1]), &args); err != nil {
				return content.String(), thinking.String(), p.number(calls), err
			}
			calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{Name: tool.Function.Name, Arguments: args}})
			p.toolJSON = toolJSONBuffer{}
			p.buffer = p.buffer[end+1:]
			p.state = nemoChonkContent
		}
	}
	return content.String(), thinking.String(), p.number(calls), p.unfinished(done)
}

// unfinished reports a tool call the stream ended inside.
func (p *NemoChonkParser) unfinished(done bool) error {
	if done && (p.state == nemoChonkToolName || p.state == nemoChonkToolArgs) {
		return errors.New("nemochonk: the response ended inside a tool call")
	}
	return nil
}

// number assigns each call its index in the response.
func (p *NemoChonkParser) number(calls []api.ToolCall) []api.ToolCall {
	for i := range calls {
		calls[i].Function.Index = p.callIndex
		p.callIndex++
	}
	return calls
}
