package mlxrunner

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"

	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/types/model"
)

type grammarNode struct {
	Type     string         `json:"type"`
	Value    string         `json:"value,omitempty"`
	Elements []*grammarNode `json:"elements,omitempty"`
	Content  *grammarNode   `json:"content,omitempty"`
	Excludes []string       `json:"excludes,omitempty"`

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

func toolGrammar(frames *model.ToolCallFrames, thinkingClose []string, level string) json.RawMessage {
	if level == "parameter" && frames.FunctionOnly {
		return nil
	}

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
	var originalSchemas map[*grammarNode]json.RawMessage
	for _, call := range frames.Calls {
		schema := call.Schema
		if len(schema) == 0 || level == "function" {
			schema = json.RawMessage(`{"type":"object","additionalProperties":true}`)
		} else if strings.HasSuffix(call.Style, "_xml") {
			schema = schemaWithoutXMLPatterns(schema)
		}
		content := &grammarNode{Type: "json_schema", Style: call.Style, Schema: schema, MaxWhitespace: 1, Excludes: call.Excludes}
		if level == "parameter" && len(call.AlternateSchema) != 0 {
			alternatives, err := json.Marshal(struct {
				AnyOf []json.RawMessage `json:"anyOf"`
			}{[]json.RawMessage{schema, call.AlternateSchema}})
			if err == nil {
				if originalSchemas == nil {
					originalSchemas = make(map[*grammarNode]json.RawMessage)
				}
				originalSchemas[content] = schema
				content.Schema = alternatives
			}
		}
		region.Tags = append(region.Tags, &grammarNode{Type: "tag", Begin: call.Begin, End: call.End, Content: content})
	}

	body := region
	if len(thinkingClose) > 0 {
		body = grammarAfterThinking(region, thinkingClose, region.Triggers)
	}
	grammar := marshalGrammar(body)
	if len(grammar) > maxGrammarBytes && len(originalSchemas) > 0 {
		// Preserve parameter constraints if alternate orders exceed the cap.
		for node, schema := range originalSchemas {
			node.Schema = schema
		}
		grammar = marshalGrammar(body)
	}
	return grammar
}

// XML patterns can absorb closing tags in xgrammar. Strip pattern only in
// schema positions and keep declared property order for grammar compilation.
func schemaWithoutXMLPatterns(raw json.RawMessage) json.RawMessage {
	if len(raw) > maxGrammarBytes {
		return raw
	}
	return stripXMLPatterns(raw, maxGrammarDepth)
}

func stripXMLPatterns(raw json.RawMessage, depth int) json.RawMessage {
	if depth == 0 {
		return raw
	}
	if !bytes.Contains(raw, []byte(`"pattern"`)) {
		return raw
	}
	var schema orderedmap.Map[string, json.RawMessage]
	if len(raw) == 0 || raw[0] != '{' || json.Unmarshal(raw, &schema) != nil {
		return raw
	}
	clean := orderedmap.New[string, any]()
	for key, value := range schema.All() {
		switch key {
		case "pattern":
			continue
		case "properties", "patternProperties", "$defs", "definitions", "dependentSchemas":
			var props orderedmap.Map[string, json.RawMessage]
			if len(value) > 0 && value[0] == '{' && json.Unmarshal(value, &props) == nil {
				for name, prop := range props.All() {
					props.Set(name, stripXMLPatterns(prop, depth-1))
				}
				value, _ = json.Marshal(&props)
			}
		case "allOf", "anyOf", "oneOf", "prefixItems":
			var items []json.RawMessage
			if len(value) > 0 && value[0] == '[' && json.Unmarshal(value, &items) == nil {
				for i, item := range items {
					items[i] = stripXMLPatterns(item, depth-1)
				}
				value, _ = json.Marshal(items)
			}
		case "items", "additionalProperties", "unevaluatedProperties", "unevaluatedItems", "contains", "if", "then", "else", "not", "propertyNames":
			value = stripXMLPatterns(value, depth-1)
		}
		clean.Set(key, value)
	}
	out, err := json.Marshal(clean)
	if err != nil {
		return raw
	}
	return out
}
