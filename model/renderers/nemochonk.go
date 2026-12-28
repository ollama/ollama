package renderers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/types/model"
)

// NemoChonkRenderer renders Mistral's v15 instruct format (tekken) for
// NemoChonk (Mistral 5), as mistral_common encodes it: system prompts, the
// tool list and the reasoning effort lead the conversation, and earlier
// reasoning stays in assistant turns.
type NemoChonkRenderer struct{}

func (*NemoChonkRenderer) LeadingBOS() string { return "<s>" }

// The model always reasons; its effort is low, high (the default) or max.
// "low" comes first so a request that turns thinking off gets the least.
func (*NemoChonkRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{"low", true, "high", "max"}, Default: "high"}
}

func nemoChonkEffort(think *api.ThinkValue) (string, error) {
	if think == nil || think.Value == nil {
		return "high", nil
	}
	switch v := think.Value.(type) {
	case bool:
		if v {
			return "high", nil
		}
		return "", fmt.Errorf("nemochonk: reasoning cannot be disabled; use the low reasoning effort")
	case string:
		switch v {
		case "low", "high", "max":
			return v, nil
		}
	}
	return "", fmt.Errorf("nemochonk: unknown reasoning effort %v (want low, high or max)", think.Value)
}

func (r *NemoChonkRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	segments, err := r.RenderSegments(messages, tools, think)
	if err != nil {
		return "", err
	}
	return JoinSegments(segments), nil
}

// RenderSegments marks message text, tool definitions, calls and results as
// content, as mistral_common encodes them.
func (*NemoChonkRenderer) RenderSegments(messages []api.Message, tools []api.Tool, think *api.ThinkValue) ([]Segment, error) {
	effort, err := nemoChonkEffort(think)
	if err != nil {
		return nil, err
	}
	// The tool list and the settings go before the first user turn, and a
	// conversation without one has neither.
	var header []Segment
	if len(tools) > 0 {
		encoded, err := nemoChonkTools(tools)
		if err != nil {
			return nil, err
		}
		header = append(header, Segment{Text: "[AVAILABLE_TOOLS]"}, Segment{Text: encoded, Content: true}, Segment{Text: "[/AVAILABLE_TOOLS]"})
	}
	header = append(header, Segment{Text: `[MODEL_SETTINGS]{"reasoning_effort": "` + effort + `"}[/MODEL_SETTINGS]`})
	writeHeader := func(b *segmentBuilder) {
		for _, s := range header {
			b.write(s.Text, s.Content)
		}
		header = nil
	}

	var b segmentBuilder
	b.control("<s>")
	// Like mistral_common's v15 normalizer, consecutive messages of one role
	// form one turn, and a turn's tool results follow its calls' order.
	var callIDs []string
	firstImage := make([]int, len(messages))
	images := 0
	for i, m := range messages {
		if len(m.Images) > 0 && m.Role != "user" && m.Role != "tool" {
			return nil, fmt.Errorf("nemochonk: %s messages cannot have images", m.Role)
		}
		firstImage[i] = images
		images += len(m.Images)
	}
	for i := 0; i < len(messages); {
		j := i
		for j < len(messages) && messages[j].Role == messages[i].Role {
			j++
		}
		turn := messages[i:j]
		switch messages[i].Role {
		case "system":
			for _, m := range turn {
				b.control("[SYSTEM_PROMPT]")
				b.content(m.Content)
				b.control("[/SYSTEM_PROMPT]")
			}
		case "user":
			writeHeader(&b)
			b.control("[INST]")
			writeNemoChonkContent(&b, turn, firstImage[i])
			b.control("[/INST]")
		case "assistant":
			var out segmentBuilder
			var calls []api.ToolCall
			thinking := false
			text := false // the turn's last chunk is text, so the next text is a new paragraph
			for _, m := range turn {
				if m.Thinking != "" {
					out.control("[THINK]")
					out.content(m.Thinking)
					out.control("[/THINK]")
					thinking, text = true, false
				}
				if m.Content != "" {
					if text {
						out.content("\n\n")
					}
					out.content(m.Content)
					text = true
				}
				calls = append(calls, m.ToolCalls...)
			}
			prefill := j == len(messages) && len(calls) == 0
			segments := out.Segments()
			if prefill && !thinking && len(segments) > 0 {
				// mistral_common strips the trailing spaces of a text prefill.
				last := &segments[len(segments)-1]
				last.Text = strings.TrimRight(last.Text, " ")
			}
			for _, s := range segments {
				b.write(s.Text, s.Content)
			}
			for _, call := range calls {
				args, err := toolargs.RenderOrderedValues(&call.Function.Arguments)
				if err != nil {
					return nil, err
				}
				encoded, err := PythonJSON(args, 0)
				if err != nil {
					return nil, err
				}
				b.control("[TOOL_CALLS]")
				b.content(call.Function.Name)
				b.control("[ARGS]")
				b.content(encoded)
				callIDs = append(callIDs, call.ID)
			}
			// A final assistant turn is a prefill the model continues.
			if !prefill {
				b.control("</s>")
			}
		case "tool":
			// The format carries no call IDs, so results must follow the calls'
			// order. Results with an unknown ID keep their order, after the rest.
			order := make(map[string]int, len(callIDs))
			for k, id := range callIDs {
				if id != "" {
					order[id] = k
				}
			}
			// The OpenAI adapter splits multipart results into consecutive
			// messages with the same call ID. Keep each result together.
			type result struct {
				parts      []api.Message
				firstImage int
				rank       int
			}
			var results []result
			for start := 0; start < len(turn); {
				id := turn[start].ToolCallID
				end := start + 1
				for id != "" && end < len(turn) && turn[end].ToolCallID == id {
					end++
				}
				rank, ok := order[id]
				if !ok {
					rank = len(callIDs)
				}
				results = append(results, result{turn[start:end], firstImage[i+start], rank})
				start = end
			}
			slices.SortStableFunc(results, func(x, y result) int { return x.rank - y.rank })
			for _, r := range results {
				b.control("[TOOL_RESULTS]")
				writeNemoChonkContent(&b, r.parts, r.firstImage)
				b.control("[/TOOL_RESULTS]")
			}
			callIDs = nil
		default:
			return nil, fmt.Errorf("nemochonk: unsupported role %q", messages[i].Role)
		}
		i = j
	}
	return b.Segments(), nil
}

// v15 puts a single trailing image chunk before the text in a user turn
// or tool result. Leave interleaved images and explicit inline tags in place.
func writeNemoChonkContent(b *segmentBuilder, parts []api.Message, firstImage int) {
	last := parts[len(parts)-1]
	if len(parts) > 1 && len(last.Images) == 1 && last.Content == "" &&
		!slices.ContainsFunc(parts[:len(parts)-1], func(m api.Message) bool { return len(m.Images) > 0 }) {
		b.control(fmt.Sprintf("[img-%d]", firstImage))
		parts = parts[:len(parts)-1]
	}
	text := false
	for _, m := range parts {
		text = writeNemoChonkMessage(b, m, firstImage, text && m.Role == "user")
		firstImage += len(m.Images)
	}
}

// writeNemoChonkMessage writes a message's text and image tags. An image goes
// where the text has its [img-N] or an [img], or else before the text. Text
// that directly follows an earlier user message starts a new paragraph.
func writeNemoChonkMessage(b *segmentBuilder, m api.Message, firstImage int, text bool) bool {
	content := m.Content
	tags := make(map[string]bool, len(m.Images))
	for i := range m.Images {
		tag := fmt.Sprintf("[img-%d]", firstImage+i)
		tags[tag] = true
		if strings.Contains(content, tag) {
			continue
		}
		if before, after, ok := strings.Cut(content, "[img]"); ok {
			content = before + tag + after
			continue
		}
		b.control(tag)
		text = false
	}
	write := func(s string) {
		if s == "" {
			return
		}
		if text {
			b.content("\n\n")
		}
		b.content(s)
		text = true
	}
	start := 0
	for _, span := range indexedImageTag.FindAllStringIndex(content, -1) {
		if tag := content[span[0]:span[1]]; tags[tag] {
			write(content[start:span[0]])
			b.control(tag)
			start, text = span[1], false
		}
	}
	write(content[start:])
	return text
}

// nemoChonkTools encodes the tool list as mistral_common does: the tool type
// defaults to "function", the description to "", and the parameters keep only
// the fields the client sent.
func nemoChonkTools(tools []api.Tool) (string, error) {
	type function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	}
	type tool struct {
		Type     string   `json:"type"`
		Function function `json:"function"`
	}
	out := make([]tool, len(tools))
	for i, t := range tools {
		params, err := nemoChonkParameters(t.Function.Parameters)
		if err != nil {
			return "", err
		}
		typ := t.Type
		if typ == "" {
			typ = "function"
		}
		out[i] = tool{typ, function{t.Function.Name, t.Function.Description, params}}
	}
	return PythonJSON(out, 0)
}

// nemoChonkParameters encodes a tool's parameters without the empty type and
// null properties that Ollama's struct writes for fields the client left out,
// and keeps a "required" list the client sent empty.
func nemoChonkParameters(p api.ToolFunctionParameters) (json.RawMessage, error) {
	encoded, err := json.Marshal(p)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(encoded))
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	var b bytes.Buffer
	field := func(key string, value []byte) {
		if b.Len() > 0 {
			b.WriteByte(',')
		}
		k, _ := json.Marshal(key)
		b.Write(k)
		b.WriteByte(':')
		b.Write(value)
	}
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return nil, err
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, err
		}
		switch {
		case key == "type" && p.Type == "":
			continue
		case key == "properties":
			if p.Required != nil && len(p.Required) == 0 {
				field("required", []byte("[]"))
			}
			if p.Properties == nil {
				continue
			}
		}
		field(key.(string), value)
	}
	return json.RawMessage("{" + b.String() + "}"), nil
}
