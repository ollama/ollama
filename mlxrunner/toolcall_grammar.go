package mlxrunner

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/types/model"
)

const (
	toolObjectOpen     = "{"
	toolObjectClose    = "}"
	toolParameterOpen  = "<parameter="
	toolParameterClose = "</parameter>"
	// These Unicode space characters are valid inside a tool name. A name
	// must start and end with a non-space character, as in the renderer.
	toolNameSpaces = `\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000`
	// Use one state after a name character and one after a space. Nested
	// repetitions make XGrammar recheck many tokens inside each word.
	toolNameGBNF = "name ::= name-char name-tail\n" +
		"name-tail ::= name-char name-tail | name-space after-space | \"\"\n" +
		"after-space ::= name-char name-tail | name-space after-space\n" +
		`name-char ::= [^<>{}"\x00-\x20\x7f-\x9f` + toolNameSpaces + "]\n" +
		"name-space ::= [ " + toolNameSpaces + "]\n"
)

// Gemma writes compact objects with bare keys and a dedicated string delimiter.
const gemmaToolArgumentFormat = `object ::= "{" (key ":" value ("," key ":" value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
key ::= [A-Za-z0-9_.\-\u00a1-\u167f\u1681-\u1fff\u200b-\u2027\u202a-\u202e\u2030-\u205e\u2060-\u2fff\u3001-\U0010ffff]+
value ::= object | array | string | number | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
string ::= "<|\"|>" stringText
`

type grammarNode struct {
	Type     string         `json:"type"`
	Value    string         `json:"value,omitempty"`
	Grammar  string         `json:"grammar,omitempty"`
	Elements []*grammarNode `json:"elements,omitempty"`
	Content  *grammarNode   `json:"content,omitempty"`
	Excludes []string       `json:"excludes,omitempty"`
	Min      *int           `json:"min,omitempty"`
	Max      *int           `json:"max,omitempty"`

	Style         string          `json:"style,omitempty"`
	MaxWhitespace int             `json:"max_whitespace_cnt,omitempty"`
	Schema        json.RawMessage `json:"json_schema,omitempty"`

	Begin    string         `json:"begin,omitempty"`
	End      string         `json:"end,omitempty"`
	Triggers []string       `json:"triggers,omitempty"`
	Tags     []*grammarNode `json:"tags,omitempty"`
}

func toolLiteral(text string) *grammarNode {
	return &grammarNode{Type: "const_string", Value: text}
}

func toolSequence(elements ...*grammarNode) *grammarNode {
	return &grammarNode{Type: "sequence", Elements: elements}
}

func grammarOptional(content *grammarNode) *grammarNode {
	return &grammarNode{Type: "optional", Content: content}
}

func grammarText(excludes []string) *grammarNode {
	return &grammarNode{Type: "any_text", Excludes: excludes}
}

func grammarAfterThinking(body *grammarNode, markers, excludes []string) *grammarNode {
	closings := make([]*grammarNode, 0, len(markers))
	for _, marker := range markers {
		closings = append(closings, toolLiteral(marker))
	}
	close := closings[0]
	if len(closings) > 1 {
		close = &grammarNode{Type: "or", Elements: closings}
	}
	// EOS stays legal while the model is thinking.
	return toolSequence(grammarText(slices.Concat(markers, excludes)), grammarOptional(toolSequence(close, body)))
}

func marshalGrammar(body *grammarNode) json.RawMessage {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(struct {
		Type   string       `json:"type"`
		Format *grammarNode `json:"format"`
	}{"structural_tag", body}); err != nil {
		// The decoder will report an invalid structural tag. Production inputs
		// have already been decoded from valid JSON.
		return json.RawMessage(`{}`)
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
}

func toolCallRegion(frames *model.ToolCallFrames) *grammarNode {
	region := &grammarNode{Type: "triggered_tags", Triggers: frames.Triggers}
	if frames.ThinkingOpen != "" {
		// A tool-like string inside a thought block remains reasoning.
		region.Triggers = slices.Concat(frames.Triggers, []string{frames.ThinkingOpen})
		region.Excludes = []string{frames.ThinkingClose}
		region.Tags = append(region.Tags, &grammarNode{
			Type: "tag", Begin: frames.ThinkingOpen, End: frames.ThinkingClose,
			Content: grammarText([]string{frames.ThinkingClose}),
		})
	}
	return region
}

func toolArgumentSchema(call model.ToolCallFrame) (*grammarNode, json.RawMessage) {
	schema := call.Schema
	if len(schema) == 0 {
		schema = json.RawMessage(`{"type":"object","additionalProperties":true}`)
	} else if strings.HasSuffix(call.Style, "_xml") {
		// XML patterns can absorb closing tags in XGrammar.
		schema = schemaWithoutKeyword(schema, "pattern")
	}
	content := &grammarNode{Type: "json_schema", Style: call.Style, Schema: schema, MaxWhitespace: 1, Excludes: call.Excludes}
	if len(call.AlternateSchema) != 0 {
		if alternatives, err := json.Marshal(struct {
			AnyOf []json.RawMessage `json:"anyOf"`
		}{[]json.RawMessage{schema, call.AlternateSchema}}); err == nil {
			content.Schema = alternatives
			return content, schema
		}
	}
	return content, nil
}

// toolFormatGrammar describes a wire format independently of the offered tools.
func toolFormatGrammar(frames *model.ToolCallFrames, thinkingClose []string) json.RawMessage {
	if frames.Open == "" || len(frames.Calls) == 0 {
		return nil
	}
	format := frames.Calls[0]
	if format.Style == "gemma" {
		text, err := gemmaToolFormatGBNF(frames, thinkingClose)
		if err != nil {
			return nil
		}
		return marshalGrammar(&grammarNode{Type: "grammar", Grammar: text})
	}
	name := &grammarNode{Type: "grammar", Grammar: "root" + strings.TrimPrefix(toolNameGBNF, "name")}
	content := []*grammarNode{name}
	if frames.Arguments != "" {
		content = append(content, toolLiteral(frames.Arguments))
	}
	switch format.Style {
	case "qwen_xml":
		whitespace := &grammarNode{Type: "grammar", Grammar: `root ::= [ \t\r\n]*`}
		property := &grammarNode{Type: "grammar", Grammar: `root ::= [^>\x00-\x1f\x7f]+`}
		parameter := toolSequence(whitespace, toolLiteral(toolParameterOpen), property, toolLiteral(">"),
			grammarText([]string{toolParameterClose}), toolLiteral(toolParameterClose))
		content = append(content, &grammarNode{Type: "repeat", Content: parameter, Min: new(0), Max: new(-1)}, whitespace)
	default:
		return nil
	}
	region := toolCallRegion(frames)
	region.Tags = append(region.Tags, &grammarNode{
		Type: "tag", Begin: frames.Open, End: format.End, Content: toolSequence(content...),
	})
	if len(thinkingClose) > 0 {
		region = grammarAfterThinking(region, thinkingClose, region.Triggers)
	}
	return marshalGrammar(region)
}

// Keep Gemma's compact text and call rules separate. Expanding this format
// through schema dispatch makes its small draft batches substantially slower.
func gemmaToolFormatGBNF(frames *model.ToolCallFrames, thinkingClose []string) (string, error) {
	var grammar strings.Builder
	if len(thinkingClose) == 0 {
		grammar.WriteString("root ::= conversation\n")
	} else {
		close := make([]string, len(thinkingClose))
		for i, marker := range thinkingClose {
			close[i] = strconv.Quote(marker)
		}
		fmt.Fprintf(&grammar, "root ::= thoughtText ((%s) conversation)?\n", strings.Join(close, " | "))
	}
	grammar.WriteString("conversation ::= outside ((call | thought) outside)*\n")
	fmt.Fprintf(&grammar, "call ::= %q name object %q\n", frames.Open, frames.Calls[0].End)
	fmt.Fprintf(&grammar, "thought ::= %q thoughtText %q\n", frames.ThinkingOpen, frames.ThinkingClose)
	outside, err := xgrammar.TextBeforeMarkersGBNF("outside", slices.Concat(frames.Triggers, []string{frames.ThinkingOpen, frames.ThinkingClose})...)
	if err != nil {
		return "", err
	}
	inside, err := xgrammar.TextBeforeMarkersGBNF("thoughtText", append([]string{frames.ThinkingClose}, thinkingClose...)...)
	if err != nil {
		return "", err
	}
	// A tool closer inside a fallback string would terminate the parser's frame.
	stringText, err := xgrammar.TextThroughMarkerGBNF("stringText", `<|"|>`, frames.Calls[0].End)
	if err != nil {
		return "", err
	}
	grammar.WriteString(toolNameGBNF)
	grammar.WriteString(gemmaToolArgumentFormat)
	grammar.WriteString(stringText)
	grammar.WriteString(outside)
	grammar.WriteString(inside)
	return grammar.String(), nil
}

func selectedArgumentGrammar(call model.ToolCallFrame, prefix string) json.RawMessage {
	args, original := toolArgumentSchema(call)
	parts := make([]*grammarNode, 0, 4)
	if prefix != "" {
		parts = append(parts, toolLiteral(prefix))
	}
	parts = append(parts, args, toolLiteral(call.End), grammarText(nil))
	body := toolSequence(parts...)
	tag := marshalGrammar(body)
	if len(tag) > maxGrammarBytes && original != nil {
		args.Schema = original
		return marshalGrammar(body)
	}
	return tag
}

// Canonicalize schema annotations only after an exact sender cache miss.
func toolGrammarWithoutDescriptions(source string) string {
	if !strings.Contains(source, `"description"`) {
		return source
	}
	var tag struct {
		Type   string       `json:"type"`
		Format *grammarNode `json:"format"`
	}
	decoder := json.NewDecoder(strings.NewReader(source))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&tag) != nil || !tag.Format.trimDescriptions() {
		return source
	}
	canonical := marshalGrammar(tag.Format)
	if len(canonical) > maxGrammarBytes {
		return source
	}
	return string(canonical)
}

func (node *grammarNode) trimDescriptions() bool {
	if node == nil {
		return false
	}
	schema := schemaWithoutKeyword(node.Schema, "description")
	changed := !bytes.Equal(node.Schema, schema)
	node.Schema = schema
	for _, child := range node.Tags {
		changed = child.trimDescriptions() || changed
	}
	for _, child := range node.Elements {
		changed = child.trimDescriptions() || changed
	}
	return node.Content.trimDescriptions() || changed
}

// Preserve declared property order and visit only positions containing schemas.
func schemaWithoutKeyword(raw json.RawMessage, keyword string) json.RawMessage {
	if len(raw) > maxGrammarBytes {
		return raw
	}
	return trimToolSchema(raw, keyword, []byte(`"`+keyword+`"`), maxGrammarDepth)
}

func trimToolSchema(raw json.RawMessage, keyword string, marker []byte, depth int) json.RawMessage {
	if depth == 0 || len(raw) == 0 || raw[0] != '{' || !bytes.Contains(raw, marker) {
		return raw
	}
	var schema orderedmap.Map[string, json.RawMessage]
	if json.Unmarshal(raw, &schema) != nil {
		return raw
	}
	clean := orderedmap.New[string, json.RawMessage]()
	for key, value := range schema.All() {
		// Preserve a non-string description that could be a reference target.
		if key == keyword && (keyword != "description" || len(value) > 0 && value[0] == '"') {
			continue
		}
		switch key {
		case "properties", "patternProperties", "$defs", "definitions", "dependentSchemas":
			var props orderedmap.Map[string, json.RawMessage]
			if len(value) > 0 && value[0] == '{' && json.Unmarshal(value, &props) == nil {
				for name, prop := range props.All() {
					props.Set(name, trimToolSchema(prop, keyword, marker, depth-1))
				}
				value, _ = json.Marshal(&props)
			}
		case "allOf", "anyOf", "oneOf", "prefixItems":
			var items []json.RawMessage
			if len(value) > 0 && value[0] == '[' && json.Unmarshal(value, &items) == nil {
				for i, item := range items {
					items[i] = trimToolSchema(item, keyword, marker, depth-1)
				}
				value, _ = json.Marshal(items)
			}
		case "items", "additionalProperties", "unevaluatedProperties", "unevaluatedItems", "contains", "if", "then", "else", "not", "propertyNames":
			value = trimToolSchema(value, keyword, marker, depth-1)
		}
		clean.Set(key, value)
	}
	out, err := json.Marshal(clean)
	if err != nil {
		return raw
	}
	return out
}
