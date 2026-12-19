package renderers

import (
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/orderedmap"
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

// The 1.5 template supplies an object schema only when parameters are empty.
// The API's normal JSON encoding inserts type:"" and properties:null even
// when neither was supplied, so build the schema before applying defaults.
func (r *GlimmerRenderer) toolParameters(p api.ToolFunctionParameters) (string, error) {
	if !r.v15 {
		return glimmerJSON(p)
	}
	fields := orderedmap.New[string, any]()
	if p.Type != "" {
		fields.Set("type", p.Type)
	}
	if p.Defs != nil {
		fields.Set("$defs", p.Defs)
	}
	if p.Items != nil {
		fields.Set("items", p.Items)
	}
	if p.Required != nil {
		fields.Set("required", p.Required)
	}
	if p.Properties != nil {
		fields.Set("properties", p.Properties)
	}
	for _, k := range slices.Sorted(maps.Keys(p.Extra)) {
		fields.Set(k, p.Extra[k])
	}
	if fields.Len() == 0 {
		fields.Set("type", "object")
		fields.Set("properties", api.NewToolPropertiesMap())
	}
	if _, ok := fields.Get("additionalProperties"); !ok {
		fields.Set("additionalProperties", false)
	}
	return PythonJSON(fields, 0)
}

func glimmer15Strength(think *api.ThinkValue) string {
	if think != nil {
		switch think.Value {
		case false, "low":
			return "8"
		case "medium":
			return "32"
		case "high":
			return "256"
		}
	}
	return "512"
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
	if r.imageOffsets != nil && count > 0 {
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

func (r *GlimmerRenderer) writeSystem15(sb *strings.Builder, instructions string, imageCount int, tools []api.Tool, think *api.ThinkValue, date string) error {
	writeGlimmerMessageStart(sb, "system")
	sb.WriteString("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ")
	sb.WriteString(date)
	sb.WriteByte('.')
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
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		sb.WriteString("\n\nReasoning strength: ")
		sb.WriteString(glimmer15Strength(think))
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
