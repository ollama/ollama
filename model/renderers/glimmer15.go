package renderers

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

const glimmer15ToolSuffix = `

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as ` + "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`" + `)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.`

var (
	glimmer15Text      = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>")
	glimmer15Header    = strings.NewReplacer("\r", " ", "\n", " ")
	glimmer15Attribute = strings.NewReplacer("&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;")
)

// Escape caller-provided text before inserting any structural or image tokens.
func (r *GlimmerRenderer) escape(s string) string {
	if !r.v15 {
		return s
	}
	return glimmer15Text.Replace(s)
}

func (r *GlimmerRenderer) header(s string) string {
	if !r.v15 {
		return s
	}
	return glimmer15Header.Replace(r.escape(s))
}

func (r *GlimmerRenderer) attribute(s string) string {
	if !r.v15 {
		return s
	}
	return glimmer15Attribute.Replace(r.header(s))
}

// RenderGlimmer15WithImages distinguishes attachment positions from identical
// text in tool calls, commentary and other messages.
func RenderGlimmer15WithImages(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, map[int][]int, error) {
	r := GlimmerRenderer{v15: true, useImgTags: true, imageOffsets: make(map[int][]int)}
	prompt, err := r.Render(messages, tools, think)
	return prompt, r.imageOffsets, err
}

func glimmerImageID(tag string) int {
	digits := tag[len("[img-") : len(tag)-1]
	id, err := strconv.Atoi(digits)
	if err != nil || len(digits) > 1 && digits[0] == '0' {
		return -1 // not a canonical [img-N] placeholder
	}
	return id
}

func (r *GlimmerRenderer) writeContent(sb *strings.Builder, content string, first, count int) {
	if count > 0 && r.ImageMarker != "" {
		for i := range count {
			prefix, rest, found := strings.Cut(content, r.ImageMarker)
			if !found {
				r.missingImage = true
				return
			}
			sb.WriteString(prefix)
			if r.useImgTags {
				id := first + i
				r.imageOffsets[id] = []int{sb.Len()}
				sb.WriteString("[img-" + strconv.Itoa(id) + "]")
			} else {
				sb.WriteString("<|patch|>")
			}
			content = rest
		}
	} else if r.imageOffsets != nil && count > 0 {
		for _, span := range indexedImageTag.FindAllStringIndex(content, -1) {
			id := glimmerImageID(content[span[0]:span[1]])
			if first <= id && id < first+count {
				r.imageOffsets[id] = append(r.imageOffsets[id], sb.Len()+span[0])
			}
		}
	}
	sb.WriteString(content)
}

// String-only transports treat any [img-N] as a placeholder. Escape literal
// markers like control tokens. MLX uses offsets and keeps the original text.
func (r *GlimmerRenderer) escapeLiteralImageTags(prompt string) string {
	var out strings.Builder
	start := 0
	for _, span := range indexedImageTag.FindAllStringIndex(prompt, -1) {
		id := glimmerImageID(prompt[span[0]:span[1]])
		if _, ok := slices.BinarySearch(r.imageOffsets[id], span[0]); ok {
			continue
		}
		out.WriteString(prompt[start : span[0]+1])
		out.WriteByte(' ')
		start = span[0] + 1
	}
	if start == 0 {
		return prompt
	}
	out.WriteString(prompt[start:])
	return out.String()
}

func (r *GlimmerRenderer) writeSystem15(sb *strings.Builder, instructions string, imageCount int, tools []api.Tool, strength string) error {
	writeGlimmerMessageStart(sb, "system")
	sb.WriteString("You are an open source large language model trained by Meta Superintelligence Labs")
	if err := r.writeDates(sb); err != nil {
		return err
	}
	instructions = glimmerNormalizeSystemReasoning(instructions)
	if instructions != "" {
		sb.WriteString("\n\n")
		r.writeContent(sb, instructions, 0, imageCount)
	}
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		if err := r.writeToolDefinitions(sb, tools); err != nil {
			return err
		}
	}
	// This is the template kwarg, not the top-level response_format API option.
	if raw := r.TemplateKwargs["response_format"]; raw != nil {
		var format struct {
			Type       string `json:"type"`
			JSONSchema struct {
				Schema json.RawMessage `json:"schema"`
			} `json:"json_schema"`
		}
		if json.Unmarshal(raw, &format) == nil && format.Type == "json_schema" && len(format.JSONSchema.Schema) > 0 && format.JSONSchema.Schema[0] == '{' {
			schema, err := glimmerJSON(format.JSONSchema.Schema, false)
			if err != nil {
				return err
			}
			sb.WriteString("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ")
			sb.WriteString(r.escape(schema))
		}
	}
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		sb.WriteString("\n\nReasoning strength: ")
		sb.WriteString(strength)
		sb.WriteByte('.')
	}
	sb.WriteString(`

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
`)
	if len(tools) > 0 {
		sb.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	sb.WriteString(`- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", `)
	if len(tools) > 0 {
		sb.WriteString(`"[func_name] (e.g., `)
		sb.WriteString(r.header(tools[0].Function.Name))
		sb.WriteString(`)", `)
	}
	sb.WriteString(`"user".`)
	sb.WriteString(glimmerEndTurn)
	return nil
}
