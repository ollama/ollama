package parsers

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/harmony"
)

type Parser interface {
	// Init initializes the parser with tools, optional last message for chat prefill, and think value
	// Returns processed tools if the parser needs to modify them (e.g., harmony renames them)
	Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool
	// Add processes streamed content and returns parsed content, thinking, and tool calls
	// The done flag indicates if this is the last chunk (used for draining accumulators)
	Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error)
	// PreservedTokens returns parser grammar tokens that must remain visible in
	// llama-server detokenized output for this parser to recognize boundaries.
	PreservedTokens() []string
	// ThinkingClose returns the strings any of which ends the thinking the
	// response begins with, or none when it starts in content. Answered after
	// Init, which decides that from the think value, a prefill, and the
	// parser's default.
	ThinkingClose() []string
	HasToolSupport() bool
	HasThinkingSupport() bool
}

// CutOffParser is a Parser that needs to know if the token limit ended the
// response. What it has by then can look like a whole tool call.
type CutOffParser interface {
	Parser
	// CutOff is called before the last Add, which then leaves out an unfinished
	// call instead of returning an error for it.
	CutOff()
}

// ThinkingTagger is implemented by parsers that delimit thinking with literal
// tags. The tags let a runner cap how many tokens are spent inside a thinking
// block and force the block closed once the budget is exhausted.
type ThinkingTagger interface {
	// ThinkingTags returns the opening and closing delimiters of the thinking
	// block, or empty strings when the parser has no such block.
	ThinkingTags() (start, end string)
}

// ThinkingTagsForParser returns the thinking delimiters of a parser, if it
// exposes any.
func ThinkingTagsForParser(p Parser) (start, end string) {
	if p == nil || !p.HasThinkingSupport() {
		return "", ""
	}
	tagger, ok := p.(ThinkingTagger)
	if !ok {
		return "", ""
	}
	return tagger.ThinkingTags()
}

// ThinkingTagsAsText is implemented by a parser whose thinking tags are
// ordinary text in its model's vocabulary rather than special tokens: each tag
// is several tokens, and the token after it can merge with the tag's last
// byte ("<th" "ink" ">\n"). A runner that matches a tag as one exact token
// sequence never sees such a tag, so the budget must not be armed on it: it
// would be reported as applied and not hold, and in the rare case the opening
// did match, the forced close would land in the answer.
type ThinkingTagsAsText interface {
	ThinkingTagsAreText() bool
}

// ThinkingTagsAreTextForParser reports whether a parser's thinking tags are
// ordinary text (see ThinkingTagsAsText). A parser that does not say so has
// special-token tags, which every runner matches.
func ThinkingTagsAreTextForParser(p Parser) bool {
	if p == nil {
		return false
	}
	t, ok := p.(ThinkingTagsAsText)
	return ok && t.ThinkingTagsAreText()
}

type ParserConstructor func() Parser

type ParserRegistry struct {
	constructors map[string]ParserConstructor
}

func (r *ParserRegistry) Register(name string, constructor ParserConstructor) {
	r.constructors[name] = constructor
}

var registry = ParserRegistry{
	constructors: make(map[string]ParserConstructor),
}

func Register(name string, constructor ParserConstructor) {
	registry.Register(name, constructor)
}

func ParserForName(name string) Parser {
	if parser, ok := registry.constructors[name]; ok {
		return parser()
	}
	var p Parser

	switch name {
	case "ripple":
		p = &RippleParser{}
	case "qwen3":
		p = &Qwen3Parser{hasThinkingSupport: false, defaultThinking: false}
	case "qwen3-thinking":
		p = &Qwen3Parser{hasThinkingSupport: true, defaultThinking: true}
	case "qwen3.5":
		p = &Qwen35Parser{}
	case "qwen4":
		// qwen4 answers into the same open think block and XML tool markup
		p = &Qwen35Parser{closedThinkPrefill: true}
	case "ornith":
		p = &Qwen35Parser{}
	case "molmoweb2":
		return &molmoWeb2Parser{}
	case "qwen3-coder":
		p = &Qwen3CoderParser{}
	case "qwen3-vl-instruct":
		p = &Qwen3VLParser{hasThinkingSupport: false}
	case "qwen3-vl-thinking":
		p = &Qwen3VLParser{hasThinkingSupport: true}
	case "ministral":
		p = &MinistralParser{hasThinkingSupport: false}
	case "nemochonk":
		p = &NemoChonkParser{}
	case "passthrough":
		return &PassthroughParser{}
	case "harmony":
		return harmony.NewHarmonyMessageHandler()
	case "cogito":
		return &CogitoParser{}
	case "deepseek3":
		return &DeepSeek3Parser{hasThinkingSupport: true}
	case "deepseek-v41":
		return &DeepSeekV41Parser{}
	case "olmo3":
		return &Olmo3Parser{}
	case "olmo3-think":
		return &Olmo3ThinkParser{}
	case "nemotron-3-nano", "nemotron-3.5-nano":
		return &Nemotron3NanoParser{}
	case "functiongemma":
		return &FunctionGemmaParser{}
	case "glm-5.3":
		return &glm53Parser{}
	case "glm-4.7":
		return &GLM47Parser{}
	case "flint":
		return &FlintParser{}
	case "gemma4":
		return &Gemma4Parser{hasThinkingSupport: true}
	case "gemma4-no-thinking":
		return &Gemma4Parser{hasThinkingSupport: false}
	case "glm-ocr":
		return &GlmOcrParser{}
	case "lfm2":
		return &LFM2Parser{hasThinkingSupport: false}
	case "lfm2-thinking":
		return &LFM2Parser{hasThinkingSupport: true}
	case "lfm3":
		return &LFM3Parser{}
	case "lfm3-omni":
		return &Qwen3CoderParser{}
	case "lfm3-audio":
		return &LFM3AudioParser{}
	case "laguna":
		return &LagunaParser{}
	case "poolside-v1":
		return &LagunaV8Parser{}
	case "cohere":
		return &CohereParser{}
	case "glimmer":
		return &GlimmerParser{}
	default:
		return nil
	}
	return p
}

// MolmoWeb2's agent reads browser actions directly from message content.
type molmoWeb2Parser struct{ PassthroughParser }

func (*molmoWeb2Parser) PreservedTokens() []string {
	return []string{toolOpenTag, toolCloseTag}
}

type PassthroughParser struct{}

func (p *PassthroughParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	return tools // passthrough doesn't modify tools
}

func (p *PassthroughParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	return s, "", nil, nil
}

func (p *PassthroughParser) PreservedTokens() []string {
	return nil
}

func (p *PassthroughParser) ThinkingClose() []string {
	return nil
}

func (p *PassthroughParser) HasToolSupport() bool {
	return false
}

func (p *PassthroughParser) HasThinkingSupport() bool {
	return false
}

func splitAtTag(sb *strings.Builder, tag string, trimAfter bool) (string, string) {
	split := strings.SplitN(sb.String(), tag, 2)
	if len(split) == 1 {
		sb.Reset()
		return split[0], ""
	}
	before := split[0]
	before = strings.TrimRightFunc(before, unicode.IsSpace)
	after := split[1]
	if trimAfter {
		after = strings.TrimLeftFunc(after, unicode.IsSpace)
	}
	sb.Reset()
	sb.WriteString(after)
	return before, after // return events
}

// overlap returns the longest overlap between the suffix of s and the prefix of delim
func overlap(s, delim string) int {
	max := min(len(delim), len(s))
	for i := max; i > 0; i-- {
		if strings.HasSuffix(s, delim[:i]) {
			return i
		}
	}
	return 0
}

// trailingWhitespaceLen returns the length in bytes of trailing whitespace in s
func trailingWhitespaceLen(s string) int {
	remaining := s
	total := 0
	for len(remaining) > 0 {
		r, size := utf8.DecodeLastRuneInString(remaining)
		// if it's an invalid utf8 rune, assume it isn't whitespace
		if r == utf8.RuneError && size == 1 {
			break
		}
		if !unicode.IsSpace(r) {
			break
		}
		total += size
		remaining = remaining[:len(remaining)-size]
	}
	return total
}
