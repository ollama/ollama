package gbnf

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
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
key ::= key-char key-tail | json-string
key-tail ::= key-char key-tail | " " key-after-space | ""
key-after-space ::= " " key-after-space | key-char key-tail
key-char ::= [A-Za-z0-9_.$@\-\u00a1-\u167f\u1681-\u1fff\u200b-\u2027\u202a-\u202e\u2030-\u205e\u2060-\u2fff\u3001-\U0010ffff]
json-string ::= "\"" ([^"\\<\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
hex ::= [0-9a-fA-F]
value ::= object | array | string | json-string | number | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
string ::= "<|\"|>" stringText
`

// GemmaBareKeyChar reports a nonspace character allowed in an unquoted key.
func GemmaBareKeyChar(r rune) bool {
	return strings.ContainsRune("_.$@-", r) || unicode.IsLetter(r) || unicode.IsDigit(r) ||
		r >= '\u00a1' && !unicode.IsSpace(r)
}

// GemmaArgKey quotes a key when the bare spelling would be ambiguous.
func GemmaArgKey(key string) string {
	if key != "" && !strings.HasPrefix(key, " ") && !strings.HasSuffix(key, " ") &&
		strings.IndexFunc(key, func(r rune) bool { return r != ' ' && !GemmaBareKeyChar(r) }) < 0 {
		return key
	}
	encoded, _ := json.Marshal(key)
	return string(encoded)
}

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
		return GemmaToolGrammar(thinking), nil
	case "qwen_xml":
		var grammar strings.Builder
		grammar.WriteString("root ::= conversation\n")
		grammar.WriteString("conversation ::= outside (call outside)*\n")
		fmt.Fprintf(&grammar, "call ::= %q space \"<function=\" name %q parameter* space %q\n", frames.Trigger, frames.Arguments, frames.Close)
		fmt.Fprintf(&grammar, "parameter ::= space %q [^<>\\x00-\\x1f\\x7f]+ \">\" parameter-value\n", toolParameterOpen)
		grammar.WriteString(`space ::= space-char*` + "\n")
		grammar.WriteString(`space-char ::= [ \t\r\n]` + "\n")
		grammar.WriteString(toolNameGBNF(""))
		outside, err := textBeforeXMLCall("outside", frames.Trigger)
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

// GemmaToolGrammar returns Gemma's format grammar for the initial parser state.
func GemmaToolGrammar(thinking bool) string {
	if gemmaToolError != nil {
		return ""
	}
	if thinking {
		return gemmaThinkingGrammar
	}
	return gemmaContentGrammar
}

// Keep Gemma's compact text and call rules separate. Expanding this format
// through schema dispatch makes its small draft batches substantially slower.
func gemmaToolFormatBody() (string, error) {
	var grammar strings.Builder
	frames := GemmaToolCallFrames()
	grammar.WriteString("conversation ::= outside ((call | thought) outside)*\n")
	fmt.Fprintf(&grammar, "call ::= %q name object %q\n", frames.Open, frames.Close)
	fmt.Fprintf(&grammar, "thought ::= %q thoughtText %q\n", frames.ThinkingOpen, frames.ThinkingClose)
	outside, err := recursiveText("outside", "", frames.Open, frames.ThinkingOpen, frames.ThinkingClose)
	if err != nil {
		return "", err
	}
	inside, err := recursiveText("thoughtText", "", frames.ThinkingClose)
	if err != nil {
		return "", err
	}
	// A tool closer inside a fallback string would terminate the parser's frame.
	stringText, err := recursiveText("stringText", `<|"|>`, frames.Close)
	if err != nil {
		return "", err
	}
	// Gemma sometimes adds a function-style '(' before the argument object.
	grammar.WriteString(toolNameGBNF("()"))
	grammar.WriteString(gemmaToolArgumentFormat)
	grammar.WriteString(stringText)
	grammar.WriteString(outside)
	grammar.WriteString(inside)
	return grammar.String(), nil
}
