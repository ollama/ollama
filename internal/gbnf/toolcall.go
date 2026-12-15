package gbnf

import (
	"fmt"
	"strings"
)

// ToolCallFrames describes a renderer's assistant tool-call syntax.
// The layout is independent of the request's tools.
type ToolCallFrames struct {
	Trigger, Open, Arguments, Close string
	Style                           string
	ThinkingOpen, ThinkingClose     string
}

const (
	toolParameterOpen  = "<parameter="
	toolParameterClose = "</parameter>"
	// These Unicode space characters are valid inside a tool name. A name
	// must start and end with a non-space character, as in the renderer.
	toolNameSpaces = `\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000`
)

// Use one state after a name character and one after a space. Nested
// repetitions make XGrammar recheck many tokens inside each word.
func toolNameGBNF(excluded string) string {
	return "name ::= name-char name-tail\n" +
		"name-tail ::= name-char name-tail | name-space after-space | \"\"\n" +
		"after-space ::= name-char name-tail | name-space after-space\n" +
		`name-char ::= [^<>{}"\x00-\x20\x7f-\x9f` + toolNameSpaces + excluded + "]\n" +
		"name-space ::= [ " + toolNameSpaces + "]\n"
}

// Gemma writes compact objects with bare keys and a dedicated string delimiter.
const gemmaToolArgumentFormat = `object ::= "{" (key ":" value ("," key ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
key ::= [A-Za-z0-9_.\-\u00a1-\u167f\u1681-\u1fff\u200b-\u2027\u202a-\u202e\u2030-\u205e\u2060-\u2fff\u3001-\U0010ffff]+
value ::= object | array | string | number | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
string ::= "<|\"|>" stringText
`

// ToolCallFormatGBNF builds a format-only grammar without a native compiler.
func ToolCallFormatGBNF(frames *ToolCallFrames, thinking bool) (string, error) {
	if frames == nil || frames.Open == "" || frames.Close == "" {
		return "", nil
	}
	switch frames.Style {
	case "gemma":
		if *frames != GemmaToolCallFrames() {
			return "", fmt.Errorf("unrecognized Gemma tool-call markers")
		}
		if gemmaToolError != nil {
			return "", gemmaToolError
		}
		if thinking {
			return gemmaThinkingGrammar, nil
		}
		return gemmaContentGrammar, nil
	case "qwen_xml":
		var grammar strings.Builder
		grammar.WriteString("root ::= conversation\n")
		grammar.WriteString("conversation ::= outside (call outside)*\n")
		fmt.Fprintf(&grammar, "call ::= %q name %q parameter* space %q\n", frames.Open, frames.Arguments, frames.Close)
		fmt.Fprintf(&grammar, "parameter ::= space %q [^<>\\x00-\\x1f\\x7f]+ \">\" parameter-value\n", toolParameterOpen)
		grammar.WriteString(`space ::= [ \t\r\n]*` + "\n")
		grammar.WriteString(toolNameGBNF(""))
		outside, err := textBeforeSingleMarker("outside", frames.Trigger)
		if err != nil {
			return "", err
		}
		// These prefixes are markup even inside a value in the wire parser.
		reserved := []string{"</tool_call>"}
		for _, tag := range []string{"<parameter", "<function"} {
			for _, opener := range []string{"=", ">", " ", "\t", "\r", "\n"} {
				reserved = append(reserved, tag+opener)
			}
		}
		const invalidXMLText = `\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff`
		value, err := toolText("parameter-value", toolParameterClose, invalidXMLText, reserved...)
		if err != nil {
			return "", err
		}
		grammar.WriteString(outside)
		grammar.WriteString(value)
		return grammar.String(), nil
	default:
		return "", nil
	}
}

const (
	GemmaToolTrigger  = "<|tool_call>"
	GemmaToolOpen     = GemmaToolTrigger + "call:"
	GemmaToolClose    = "<tool_call|>"
	GemmaThoughtOpen  = "<|channel>"
	GemmaThoughtClose = "<channel|>"
)

func GemmaToolCallFrames() ToolCallFrames {
	return ToolCallFrames{
		Trigger: GemmaToolTrigger, Open: GemmaToolOpen, Close: GemmaToolClose,
		Style: "gemma", ThinkingOpen: GemmaThoughtOpen, ThinkingClose: GemmaThoughtClose,
	}
}

var (
	gemmaToolBody, gemmaToolError = gemmaToolFormatBody()
	gemmaContentGrammar           = "root ::= conversation\n" + gemmaToolBody
	gemmaThinkingGrammar          = fmt.Sprintf("root ::= thoughtText (%q conversation)?\n", GemmaThoughtClose) + gemmaToolBody
)

// GemmaToolGrammar recognizes only the exact format rules whose outside-text
// states share a token mask.
func GemmaToolGrammar(source string) (thinking, ok bool) {
	if gemmaToolError != nil {
		return false, false
	}
	switch source {
	case gemmaContentGrammar:
		return false, true
	case gemmaThinkingGrammar:
		return true, true
	default:
		return false, false
	}
}

// Keep Gemma's compact text and call rules separate. Expanding this format
// through schema dispatch makes its small draft batches substantially slower.
func gemmaToolFormatBody() (string, error) {
	var grammar strings.Builder
	frames := GemmaToolCallFrames()
	grammar.WriteString("conversation ::= outside ((call | thought) outside)*\n")
	fmt.Fprintf(&grammar, "call ::= %q name object %q\n", frames.Open, frames.Close)
	fmt.Fprintf(&grammar, "thought ::= %q thoughtText %q\n", frames.ThinkingOpen, frames.ThinkingClose)
	outside, err := toolText("outside", "", "", frames.Trigger, frames.ThinkingOpen, frames.ThinkingClose)
	if err != nil {
		return "", err
	}
	inside, err := toolText("thoughtText", "", "", frames.ThinkingClose)
	if err != nil {
		return "", err
	}
	// A tool closer inside a fallback string would terminate the parser's frame.
	stringText, err := toolText("stringText", `<|"|>`, "", frames.Close)
	if err != nil {
		return "", err
	}
	// Gemma sometimes adds a function-style '(' before the argument object.
	grammar.WriteString(toolNameGBNF("()"))
	grammar.WriteString(gemmaToolArgumentFormat)
	grammar.WriteString(toolTextRun)
	grammar.WriteString(stringText)
	grammar.WriteString(outside)
	grammar.WriteString(inside)
	return grammar.String(), nil
}
