package renderers

import (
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

func (r *GlimmerRenderer) writeSystem15(sb *strings.Builder, instructions string, tools []api.Tool, think *api.ThinkValue, date string) error {
	writeGlimmerMessageStart(sb, "system")
	sb.WriteString("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ")
	sb.WriteString(date)
	sb.WriteByte('.')
	instructions = glimmerNormalizeSystemReasoning(instructions)
	if instructions != "" {
		sb.WriteString("\n\n")
		sb.WriteString(instructions)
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
