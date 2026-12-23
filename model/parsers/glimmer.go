package parsers

import (
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	glimmerStartTag              = "<|start|>"
	glimmerMessageTag            = "<|message|>"
	glimmerEndMessageTag         = "<|eom|>"
	glimmerEndTurnTag            = "<|eot|>"
	glimmerAssistantHeaderPrefix = glimmerStartTag + "assistant"
	glimmerATEMCallsOpen         = "<atem:function_calls>"
	glimmerATEMCallsClose        = "</atem:function_calls>"
)

var glimmerControls = []string{glimmerStartTag, glimmerMessageTag, "<|channel|>", "<|constrain|>", "<|end|>", glimmerEndMessageTag, glimmerEndTurnTag}

// Both catalog renderers use the same recipient grammar. Tools change the
// response protocol: never expose a call until the entire turn validates.
type GlimmerParser struct {
	renderer       string
	tools          []api.Tool
	schemas        *glimmerSchemas
	prepareErr     error
	preamble       string
	started        bool
	show, buffered bool
	finish         string
	stops          []string
	requestCut     bool
	pendingContent string
	matched        *string
	incomplete     bool

	// cut records a turn stop. A tool response still waits for logical EOF.
	cut, finished  bool
	tail, runeTail string
	rawEnd         int
	frame          glimmerFrame

	raw, emitted strings.Builder
	hold         string
	marker       bool
}

func (*GlimmerParser) HasToolSupport() bool      { return true }
func (*GlimmerParser) HasThinkingSupport() bool  { return true }
func (*GlimmerParser) PreservedTokens() []string { return append([]string(nil), glimmerControls...) }

func (p *GlimmerParser) ThinkingClose() []string {
	if !p.show {
		return nil
	}
	return []string{glimmerAssistantHeaderPrefix + " to=user" + glimmerMessageTag, glimmerAssistantHeaderPrefix + glimmerMessageTag}
}

func (p *GlimmerParser) Init(tools []api.Tool, _ *api.Message, think *api.ThinkValue) []api.Tool {
	*p = GlimmerParser{renderer: p.renderer, tools: tools, show: think == nil || think.Bool()}
	return tools
}

// PrepareTools validates all active schemas once, before generation. The
// parser reuses the compiled schemas and the turn's shared output budget.
func (p *GlimmerParser) PrepareTools() error {
	if len(p.tools) > 0 && p.schemas == nil {
		p.schemas = newGlimmerSchemas()
		p.prepareErr = p.schemas.prepare(p.tools)
	}
	return p.prepareErr
}

// SetPreamble primes the next feed with the verified generation suffix.
// Only one complete recipient header may open a channel on the model's behalf.
func (p *GlimmerParser) SetPreamble(prefix string) {
	p.preamble = ""
	if _, n, _ := glimmerHeader(prefix, false); n == len(prefix) {
		p.preamble = prefix
	}
}

// SetResponseMode carries information not present in Parser.Add. The server
// knows the finish reason on the last callback, not when it opens a parser.
func (p *GlimmerParser) SetResponseMode(stream bool, finish string) {
	p.buffered = !stream
	p.finish = finish
}

// SetStops sets request strings. A match in private reasoning must not stop
// the response. Native turn endings are independent of this list.
func (p *GlimmerParser) SetStops(stops []string) {
	p.stops = nil
	for _, s := range stops {
		if s != "" {
			p.stops = append(p.stops, s)
		}
	}
}

// SetMatchedStop distinguishes a legacy worker (nil) from explicit no match
// (empty string) and a known string stripped by the worker.
func (p *GlimmerParser) SetMatchedStop(match *string) { p.matched = match }

// Stopped reports a local stop, not ordinary worker EOF.
func (p *GlimmerParser) Stopped() bool { return p.cut }

// Incomplete reports whether a cutoff discarded an unfinished tool set.
func (p *GlimmerParser) Incomplete() bool { return p.incomplete }

func (p *GlimmerParser) truncated() bool {
	if p.requestCut || !p.cut && p.finish == "length" {
		return true
	}
	if p.matched == nil {
		return (p.cut || p.finish == "stop") && len(p.stops) > 0
	}
	for _, s := range p.stops {
		if strings.HasPrefix(*p.matched, s) {
			return true
		}
	}
	return false
}

// Both pinned tokenizers have the same turn stops and content-only specials.
func glimmerStop(token string, tools bool) bool {
	if token == glimmerEndTurnTag || token == "<|end_of_text|>" {
		return true
	}
	if tools {
		return false
	}
	switch token[2 : len(token)-2] {
	case "begin_of_text", "finetune_right_pad", "image_end", "image_start", "image", "patch", "vid_end", "vid_frame_separator", "vid_start", "video":
		return true
	}
	raw, ok := strings.CutPrefix(token[2:len(token)-2], "reserved_special_token_")
	if !ok {
		return false
	}
	n, err := strconv.Atoi(raw)
	if err != nil || strconv.Itoa(n) != raw || n < 2 || n > 2047 {
		return false
	}
	switch n {
	case 7, 8, 18, 22, 23, 80, 81, 82, 83, 87, 90, 91, 92:
		return false
	}
	return true
}

func glimmerCutStop(s string, tools, final bool) (string, string, bool) {
	for pos := 0; pos < len(s); {
		i := strings.IndexByte(s[pos:], '<')
		if i < 0 {
			break
		}
		pos += i
		rem := s[pos:]
		if !final && rem == "<" {
			return s[:pos], rem, false
		}
		if strings.HasPrefix(rem, "<|") {
			j := strings.IndexByte(rem[2:min(40, len(rem))], '>')
			if j >= 1 && rem[j+1] == '|' && glimmerStop(rem[:j+3], tools) {
				return s[:pos], "", true
			}
			if !final && j < 0 && len(rem) < 40 && !strings.ContainsAny(rem[2:], "< \n\t") &&
				(strings.HasPrefix(glimmerEndTurnTag, rem) || strings.HasPrefix("<|end_of_text|>", rem) ||
					!tools && glimmerSpecialPrefix(rem)) {
				return s[:pos], rem, false
			}
		}
		pos++
	}
	return s, "", false
}

func glimmerSpecialPrefix(s string) bool {
	for _, name := range []string{"begin_of_text", "finetune_right_pad", "image_end", "image_start", "image", "patch", "vid_end", "vid_frame_separator", "vid_start", "video", "reserved_special_token_"} {
		if strings.HasPrefix("<|"+name+"|>", s) {
			return true
		}
	}
	return strings.HasPrefix(s, "<|reserved_special_token_")
}
