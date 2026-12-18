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

func (*NemoChonkRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	effort, err := nemoChonkEffort(think)
	if err != nil {
		return "", err
	}
	// The tool list and the settings go before the first user turn, and a
	// conversation without one has neither.
	header := `[MODEL_SETTINGS]{"reasoning_effort": "` + effort + `"}[/MODEL_SETTINGS]`
	if len(tools) > 0 {
		encoded, err := nemoChonkTools(tools)
		if err != nil {
			return "", err
		}
		header = "[AVAILABLE_TOOLS]" + encoded + "[/AVAILABLE_TOOLS]" + header
	}

	var b strings.Builder
	b.WriteString("<s>")
	// Like mistral_common's v15 normalizer, consecutive messages of one role
	// form one turn, and a turn's tool results follow its calls' order.
	var callIDs []string
	for i := 0; i < len(messages); {
		j := i
		for j < len(messages) && messages[j].Role == messages[i].Role {
			if len(messages[j].Images) > 0 {
				return "", fmt.Errorf("nemochonk: image input is not supported yet")
			}
			j++
		}
		turn := messages[i:j]
		switch messages[i].Role {
		case "system":
			for _, m := range turn {
				b.WriteString("[SYSTEM_PROMPT]" + m.Content + "[/SYSTEM_PROMPT]")
			}
		case "user":
			b.WriteString(header)
			header = ""
			var texts []string
			for _, m := range turn {
				if m.Content != "" {
					texts = append(texts, m.Content)
				}
			}
			b.WriteString("[INST]" + strings.Join(texts, "\n\n") + "[/INST]")
		case "assistant":
			var out strings.Builder
			var calls []api.ToolCall
			thinking := false
			text := false // the turn's last chunk is text, so the next text is a new paragraph
			for _, m := range turn {
				if m.Thinking != "" {
					out.WriteString("[THINK]" + m.Thinking + "[/THINK]")
					thinking, text = true, false
				}
				if m.Content != "" {
					if text {
						out.WriteString("\n\n")
					}
					out.WriteString(m.Content)
					text = true
				}
				calls = append(calls, m.ToolCalls...)
			}
			prefill := j == len(messages) && len(calls) == 0
			if prefill && !thinking {
				// mistral_common strips the trailing spaces of a text prefill.
				b.WriteString(strings.TrimRight(out.String(), " "))
			} else {
				b.WriteString(out.String())
			}
			for _, call := range calls {
				args, err := toolargs.RenderOrderedValues(&call.Function.Arguments)
				if err != nil {
					return "", err
				}
				encoded, err := PythonJSON(args, 0)
				if err != nil {
					return "", err
				}
				b.WriteString("[TOOL_CALLS]" + call.Function.Name + "[ARGS]" + encoded)
				callIDs = append(callIDs, call.ID)
			}
			// A final assistant turn is a prefill the model continues.
			if !prefill {
				b.WriteString("</s>")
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
			rank := func(m api.Message) int {
				if k, ok := order[m.ToolCallID]; ok && m.ToolCallID != "" {
					return k
				}
				return len(callIDs)
			}
			results := slices.Clone(turn)
			slices.SortStableFunc(results, func(x, y api.Message) int { return rank(x) - rank(y) })
			for _, m := range results {
				b.WriteString("[TOOL_RESULTS]" + m.Content + "[/TOOL_RESULTS]")
			}
			callIDs = nil
		default:
			return "", fmt.Errorf("nemochonk: unsupported role %q", messages[i].Role)
		}
		i = j
	}
	return b.String(), nil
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
