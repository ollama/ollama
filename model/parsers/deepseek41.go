package parsers

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

const (
	deepseek41ThinkClose = "</think>"
	deepseek41CallsOpen  = "<｜DSML｜ calls>"
	deepseek41CallsClose = "</｜DSML｜ calls>"
	deepseek41InvokeOpen = "<｜DSML｜ invoke name=\""
	deepseek41InvokeEnd  = "</｜DSML｜ invoke>"
	deepseek41ParamOpen  = "<｜DSML｜ parameter name=\""
	deepseek41ParamEnd   = "</｜DSML｜ parameter>"
)

type deepseek41ParserState uint8

const (
	deepseek41Reasoning deepseek41ParserState = iota
	deepseek41Content
	deepseek41Calls
)

type DeepSeekV41Parser struct {
	state      deepseek41ParserState
	buffer     string
	callIndex  int
	blockCalls []api.ToolCall
	invocation *api.ToolCall
	parameter  *deepseek41Parameter
}

type deepseek41Parameter struct {
	name     string
	isString bool
	scanFrom int
}

func (*DeepSeekV41Parser) HasToolSupport() bool     { return true }
func (*DeepSeekV41Parser) HasThinkingSupport() bool { return true }

func (p *DeepSeekV41Parser) PreservedTokens() []string {
	return []string{deepseek41ThinkClose, "｜DSML｜"}
}

func (p *DeepSeekV41Parser) ThinkingClose() []string {
	if p.state == deepseek41Reasoning {
		return []string{deepseek41ThinkClose}
	}
	return nil
}

func (p *DeepSeekV41Parser) Init(tools []api.Tool, lastMessage *api.Message, think *api.ThinkValue) []api.Tool {
	*p = DeepSeekV41Parser{state: deepseek41Reasoning}
	if (think != nil && think.Value != nil && !think.Bool()) || (lastMessage != nil && lastMessage.Role == "assistant") {
		p.state = deepseek41Content
	}
	return tools
}

func (p *DeepSeekV41Parser) Add(chunk string, done bool) (content, thinking string, calls []api.ToolCall, err error) {
	p.buffer += chunk
	for {
		switch p.state {
		case deepseek41Reasoning:
			if at := strings.Index(p.buffer, deepseek41ThinkClose); at >= 0 {
				thinking += p.buffer[:at]
				p.buffer = p.buffer[at+len(deepseek41ThinkClose):]
				p.state = deepseek41Content
				continue
			}
			if done {
				thinking += p.buffer
				p.buffer = ""
			} else {
				keep := overlap(p.buffer, deepseek41ThinkClose)
				thinking += p.buffer[:len(p.buffer)-keep]
				p.buffer = p.buffer[len(p.buffer)-keep:]
			}
			return content, thinking, calls, nil
		case deepseek41Content:
			if at := strings.Index(p.buffer, deepseek41CallsOpen); at >= 0 {
				content += strings.TrimSuffix(p.buffer[:at], "\n\n")
				p.buffer = p.buffer[at+len(deepseek41CallsOpen):]
				p.state = deepseek41Calls
				continue
			}
			if done {
				content += p.buffer
				p.buffer = ""
			} else {
				keep := overlap(p.buffer, deepseek41CallsOpen)
				keep += trailingWhitespaceLen(p.buffer[:len(p.buffer)-keep])
				content += p.buffer[:len(p.buffer)-keep]
				p.buffer = p.buffer[len(p.buffer)-keep:]
			}
			return content, thinking, calls, nil
		case deepseek41Calls:
			complete, err := p.consumeToolBlock()
			if err != nil {
				return content, thinking, calls, err
			}
			if !complete {
				if done {
					return content, thinking, calls, fmt.Errorf("incomplete DeepSeek V4.1 tool call block")
				}
				return content, thinking, calls, nil
			}
			calls = append(calls, p.blockCalls...)
			p.callIndex += len(p.blockCalls)
			p.blockCalls = nil
			p.state = deepseek41Content
			continue
		}
	}
}

// consumeToolBlock reads one level of the grammar at a time. While a parameter
// is open, invocation and block closing tags belong to the parameter value.
func (p *DeepSeekV41Parser) consumeToolBlock() (bool, error) {
	for {
		if param := p.parameter; param != nil {
			at := strings.Index(p.buffer[param.scanFrom:], deepseek41ParamEnd)
			if at < 0 {
				param.scanFrom = max(0, len(p.buffer)-len(deepseek41ParamEnd)+1)
				return false, nil
			}
			at += param.scanFrom
			raw := p.buffer[:at]
			var value any = raw
			if !param.isString {
				if err := json.Unmarshal([]byte(raw), &value); err != nil {
					return false, fmt.Errorf("DeepSeek V4.1 parameter %q: %w", param.name, err)
				}
			}
			p.invocation.Function.Arguments.Set(param.name, value)
			p.buffer = p.buffer[at+len(deepseek41ParamEnd):]
			p.parameter = nil
			continue
		}

		p.buffer = strings.TrimLeftFunc(p.buffer, unicode.IsSpace)
		if !utf8.FullRuneInString(p.buffer) {
			return false, nil
		}
		if p.invocation == nil {
			if after, ok := strings.CutPrefix(p.buffer, deepseek41CallsClose); ok {
				p.buffer = after
				return true, nil
			}
			if after, ok := strings.CutPrefix(p.buffer, deepseek41InvokeOpen); ok {
				name, rest, ok := strings.Cut(after, "\">")
				if !ok {
					return false, nil
				}
				p.invocation = &api.ToolCall{Function: api.ToolCallFunction{
					Index: p.callIndex + len(p.blockCalls), Name: name, Arguments: api.NewToolCallFunctionArguments(),
				}}
				p.buffer = rest
				continue
			}
			if strings.HasPrefix(deepseek41CallsClose, p.buffer) || strings.HasPrefix(deepseek41InvokeOpen, p.buffer) {
				return false, nil
			}
			return false, fmt.Errorf("invalid DeepSeek V4.1 tool invocation")
		}

		if after, ok := strings.CutPrefix(p.buffer, deepseek41InvokeEnd); ok {
			p.blockCalls = append(p.blockCalls, *p.invocation)
			p.invocation = nil
			p.buffer = after
			continue
		}
		if after, ok := strings.CutPrefix(p.buffer, deepseek41ParamOpen); ok {
			header, rest, ok := strings.Cut(after, "\">")
			if !ok {
				return false, nil
			}
			key, flag, ok := strings.Cut(header, "\" string=\"")
			if !ok {
				return false, fmt.Errorf("missing DeepSeek V4.1 parameter type")
			}
			if flag != "true" && flag != "false" {
				return false, fmt.Errorf("invalid DeepSeek V4.1 parameter type %q", flag)
			}
			p.parameter = &deepseek41Parameter{name: key, isString: flag == "true"}
			p.buffer = rest
			continue
		}
		if strings.HasPrefix(deepseek41InvokeEnd, p.buffer) || strings.HasPrefix(deepseek41ParamOpen, p.buffer) {
			return false, nil
		}
		return false, fmt.Errorf("invalid DeepSeek V4.1 tool parameter")
	}
}
