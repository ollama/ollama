package renderers

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/types/model"
)

const (
	glimmerBOS        = "<|begin_of_text|>"
	glimmerStart      = "<|start|>"
	glimmerText       = "<|message|>"
	glimmerEndMessage = "<|eom|>"
	glimmerEndTurn    = "<|eot|>"
)

// GlimmerRenderer writes prompts like the chat templates of Muse Glimmer 1.0
// and 1.5, which differ mostly in their system message.
type GlimmerRenderer struct {
	v15         bool
	useImgTags  bool
	currentDate string
}

func (r GlimmerRenderer) LeadingBOS() string {
	return glimmerBOS
}

func (r GlimmerRenderer) Thinking() *model.Thinking {
	if r.v15 {
		return &model.Thinking{Values: []any{"low", "medium", "high", "xhigh"}, Default: "xhigh"}
	}
	return &model.Thinking{
		Values:   []any{false, "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"},
		Default:  "high",
		Disabled: []string{"none"},
	}
}

func (r GlimmerRenderer) strength(think *api.ThinkValue) string {
	var level any = true
	if think != nil {
		level = think.Value
	}
	if r.v15 {
		switch level {
		case false, "low":
			return "8"
		case "medium":
			return "32"
		case "high":
			return "256"
		}
		return "512"
	}
	switch level {
	case false:
		return "none"
	case "minimal":
		return "low"
	case "xhigh", "ultra":
		return "max"
	}
	if level, ok := level.(string); ok {
		return level
	}
	return "high"
}

func (r GlimmerRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	p, err := r.render(messages, tools, think, false)
	return p.String(), err
}

// RenderGlimmer15WithImages also returns the offsets of each image's tag, since
// the text can have tags that aren't images.
func RenderGlimmer15WithImages(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, map[int][]int, error) {
	r := GlimmerRenderer{v15: true, useImgTags: true}
	p, err := r.render(messages, tools, think, true)
	return p.String(), p.offsets, err
}

func (r GlimmerRenderer) render(all []api.Message, tools []api.Tool, think *api.ThinkValue, offsets bool) (*glimmerPrompt, error) {
	p := &glimmerPrompt{r: r, names: make(map[string]string), offsets: make(map[int][]int)}
	for _, name := range []string{"self", "user", "commentary"} {
		p.names[name] = name + "." + name
		for slices.ContainsFunc(tools, func(t api.Tool) bool { return t.Function.Name == p.names[name] }) {
			p.names[name] += "." + name
		}
	}
	var messages []glimmerMessage
	images := 0
	for i, m := range all {
		message := glimmerMessage{Message: m, image: images}
		images += len(m.Images)
		if i > 0 && m.Role == "tool" && all[i-1].Role == "tool" && m.ToolCallID != "" && m.ToolCallID == all[i-1].ToolCallID {
			result := &messages[len(messages)-1]
			result.parts = append(result.parts, message)
			continue
		}
		messages = append(messages, message)
	}
	p.escapeTags = r.useImgTags && !offsets && images > 0
	glimmerSortResults(messages)

	p.WriteString(glimmerBOS)
	isSystem := func(m glimmerMessage) bool { return m.Role == "system" || r.v15 && m.Role == "developer" }
	if r.v15 {
		var instructions glimmerMessage
		if len(messages) > 0 && isSystem(messages[0]) {
			instructions, messages = messages[0], messages[1:]
		}
		if err := p.system15(instructions, tools, think); err != nil {
			return p, err
		}
	} else if !slices.ContainsFunc(messages, isSystem) {
		if err := p.system(glimmerMessage{}, tools, think); err != nil {
			return p, err
		}
	}

	for i, m := range messages {
		switch {
		case isSystem(m):
			if !r.v15 {
				if err := p.system(m, tools, think); err != nil {
					return p, err
				}
				continue
			}
			p.start(m.Role)
			p.content(m)
			p.WriteString(glimmerEndTurn)
		case m.Role == "user":
			p.start("user")
			p.content(m)
			p.WriteString(glimmerEndTurn)
		case m.Role == "tool":
			if m.ToolName == "" && r.v15 {
				return p, errors.New("glimmer: tool message has no name or call ID")
			}
			name := p.toolName(m.ToolName)
			p.start("tool " + p.header(name))
			p.WriteString(`<tool_output name="` + p.attribute(name) + "\">\n")
			p.content(m)
			for _, part := range m.parts {
				p.content(part)
			}
			p.WriteString("\n</tool_output>" + glimmerEndTurn)
		case m.Role == "assistant":
			continued := i+1 < len(messages) && messages[i+1].Role == "assistant"
			if err := p.assistant(m, continued); err != nil {
				return p, err
			}
		}
	}
	p.WriteString(glimmerStart + "assistant")
	return p, nil
}

type glimmerMessage struct {
	api.Message
	image int              // the number of the message's first image
	parts []glimmerMessage // the rest of a tool result with images, which arrives as several messages
}

// glimmerSortResults names each tool result, and puts results with the same name
// in the order of their calls. The prompt has nothing else to tell them apart.
func glimmerSortResults(messages []glimmerMessage) {
	names := make(map[string]string)
	var calls []api.ToolCall
	for start := 0; start < len(messages); start++ {
		if m := messages[start]; m.Role != "tool" {
			if m.Role != "assistant" {
				calls = nil
			}
			for _, call := range m.ToolCalls {
				calls = append(calls, call)
				names[call.ID] = call.Function.Name
			}
			continue
		}

		results := messages[start:]
		if n := slices.IndexFunc(results, func(m glimmerMessage) bool { return m.Role != "tool" }); n >= 0 {
			results = results[:n]
		}
		// An ID that comes up twice doesn't tell which call a result is for.
		order := make(map[string]int)
		for i, call := range calls {
			if _, again := order[call.ID]; again {
				i = -1
			}
			order[call.ID] = i
		}
		seen := make(map[string]bool)
		for _, m := range results {
			if seen[m.ToolCallID] {
				order[m.ToolCallID] = -1
			}
			seen[m.ToolCallID] = true
		}
		same := make(map[string][]int)
		for i := range results {
			m := &results[i]
			if m.ToolName == "" && m.ToolCallID != "" {
				m.ToolName = m.ToolCallID
				if name := names[m.ToolCallID]; name != "" {
					m.ToolName = name
				}
			}
			if call, ok := order[m.ToolCallID]; ok && call >= 0 && calls[call].Function.Name == m.ToolName {
				same[m.ToolName] = append(same[m.ToolName], i)
			}
		}
		for _, places := range same {
			sorted := make([]glimmerMessage, len(places))
			for i, place := range places {
				sorted[i] = results[place]
			}
			slices.SortFunc(sorted, func(a, b glimmerMessage) int { return order[a.ToolCallID] - order[b.ToolCallID] })
			for i, place := range places {
				results[place] = sorted[i]
			}
		}
		calls = nil
		start += len(results) - 1
	}
}

type glimmerPrompt struct {
	strings.Builder
	r          GlimmerRenderer
	names      map[string]string // tools that have the name of another recipient, such as user.user for user
	offsets    map[int][]int     // where each image's tag is
	escapeTags bool              // the runner reads any [img-N] as an image
}

func (p *glimmerPrompt) start(header string) {
	p.WriteString(glimmerStart + header + glimmerText)
}

func (p *glimmerPrompt) assistant(m glimmerMessage, continued bool) error {
	if m.Thinking != "" {
		p.start("assistant to=self")
		p.WriteString(p.escape(m.Thinking) + glimmerEndMessage)
	}
	if len(m.ToolCalls) == 0 {
		if m.Content != "" || len(m.Images) > 0 || m.Thinking == "" {
			p.start("assistant to=user")
			p.content(m)
			p.WriteString(glimmerEndTurn)
		}
		return nil
	}

	if m.Content != "" || len(m.Images) > 0 {
		// 1.0 has no commentary. Its template leaves the text out, but Meta's
		// server doesn't.
		if p.r.v15 {
			p.start("assistant to=commentary")
		} else {
			p.start("assistant to=user")
		}
		p.content(m)
		p.WriteString(glimmerEndMessage)
	}
	for i, call := range m.ToolCalls {
		if i > 0 {
			p.WriteString(glimmerEndMessage)
		}
		name := p.toolName(call.Function.Name)
		p.start("assistant to=" + p.header(name))
		p.WriteString("<atem:function_calls>\n<atem:invoke name=\"" + p.attribute(name) + "\">\n")
		args, err := toolargs.RenderOrderedValues(&call.Function.Arguments)
		if err != nil {
			return err
		}
		for key, value := range args.All() {
			var text string
			if json.Unmarshal(value, &text) != nil || string(value) == "null" {
				if text, err = PythonJSON(value, 0); err != nil {
					return err
				}
			}
			p.WriteString(`<atem:parameter name="` + p.attribute(key) + `">` + p.escape(text+"</atem:parameter>\n"))
		}
		p.WriteString("</atem:invoke>\n</atem:function_calls>")
	}
	if continued {
		p.WriteString(glimmerEndMessage)
	} else {
		p.WriteString(glimmerEndTurn)
	}
	return nil
}

// toolName tells a tool apart from the model's other recipients.
func (p *glimmerPrompt) toolName(name string) string {
	return cmp.Or(p.names[name], name)
}

// content writes a message's text and images. An image goes where the text has
// its [img-N] or an [img], or else before the text.
func (p *glimmerPrompt) content(m glimmerMessage) {
	var images []int
	for id := m.image; id < m.image+len(m.Images); id++ {
		if !strings.Contains(m.Content, fmt.Sprintf("[img-%d]", id)) {
			images = append(images, id)
		}
	}
	placed := min(len(images), strings.Count(m.Content, "[img]"))
	for _, id := range images[placed:] {
		p.image(id)
	}
	images = images[:placed]

	text := m.Content
	for {
		tag := glimmerImageTag.FindStringSubmatchIndex(text)
		if tag == nil {
			p.WriteString(p.escape(text))
			return
		}
		id := -1
		if tag[2] >= 0 {
			id, _ = strconv.Atoi(text[tag[2]:tag[3]])
		} else if len(images) > 0 {
			id, images = images[0], images[1:]
		}
		if m.image <= id && id < m.image+len(m.Images) {
			p.WriteString(p.escape(text[:tag[0]]))
			p.image(id)
		} else {
			p.WriteString(p.escape(text[:tag[1]]))
		}
		text = text[tag[1]:]
	}
}

func (p *glimmerPrompt) image(id int) {
	if !p.r.useImgTags {
		p.WriteString("<|patch|>")
		return
	}
	p.offsets[id] = append(p.offsets[id], p.Len())
	fmt.Fprintf(p, "[img-%d]", id)
}

var (
	glimmerImageTag   = regexp.MustCompile(`\[img(?:-(0|[1-9][0-9]*))?\]`)
	glimmerImageText  = regexp.MustCompile(`\[(img-[0-9]+\])`)
	glimmerToken      = regexp.MustCompile(`<( *\\*\|[^\s<>]{1,64}\|>|\|[a-z0-9_]*\|?$)`)
	glimmerAttributes = strings.NewReplacer("&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;")
)

// escape keeps text such as <|eom|> from being read as the model's own tokens, by
// putting a space after the <. The parser takes it out of what the model writes.
//
// The template puts one in every <|, even in code that has it as an operator,
// such as <|> in Haskell. But it leaves the <\|eom\|> of a regular expression,
// which the model then takes for a mistake. A token can also start at the end of
// s, and end in the next part of a message.
func (p *glimmerPrompt) escape(s string) string {
	s = glimmerToken.ReplaceAllString(s, "< $1")
	if p.escapeTags {
		s = glimmerImageText.ReplaceAllString(s, "[ $1")
	}
	return s
}

func (p *glimmerPrompt) header(s string) string {
	return strings.NewReplacer("\r", " ", "\n", " ").Replace(p.escape(s))
}

func (p *glimmerPrompt) attribute(s string) string {
	return glimmerAttributes.Replace(p.header(s))
}

var glimmerReasoning = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

func (p *glimmerPrompt) date() string {
	if p.r.currentDate != "" {
		return p.r.currentDate
	}
	return time.Now().Format(time.DateOnly)
}

// system writes a 1.0 system message, or the default one if there's none.
func (p *glimmerPrompt) system(m glimmerMessage, tools []api.Tool, think *api.ThinkValue) error {
	p.start("system")
	if m.Role == "" {
		p.WriteString("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: " + p.date() + ".")
	}
	m.Content = glimmerReasoning.Replace(m.Content)
	p.content(m)
	if !strings.Contains(strings.ToLower(m.Content), "reasoning strength") {
		p.WriteString("\n\nReasoning strength: " + p.r.strength(think) + ".")
	}

	recipients := []string{`"self"`}
	var namespaces []string
	for _, tool := range tools {
		if namespace, _, _ := strings.Cut(tool.Function.Name, "."); !slices.Contains(namespaces, namespace) {
			namespaces = append(namespaces, namespace)
			recipients = append(recipients, `"`+p.escape(namespace)+`.*"`)
		}
	}
	if len(tools) > 0 {
		p.WriteString("\n\n")
		if err := p.tools(tools, namespaces); err != nil {
			return err
		}
		p.WriteString(glimmerToolExample)
	}
	p.WriteString("\n\n# Valid recipients: " + strings.Join(append(recipients, `"user"`), ", ") + "." + glimmerEndTurn)
	return nil
}

func (p *glimmerPrompt) system15(m glimmerMessage, tools []api.Tool, think *api.ThinkValue) error {
	p.start("system")
	p.WriteString("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.")
	if !strings.Contains(strings.ToLower(m.Content), "current date:") {
		p.WriteString("\n\nCurrent date: " + p.date() + ".")
	}
	m.Content = glimmerReasoning.Replace(m.Content)
	if m.Content != "" || len(m.Images) > 0 {
		p.WriteString("\n\n")
		p.content(m)
	}
	if len(tools) > 0 {
		p.WriteString("\n\n")
		if err := p.tools(tools, []string{""}); err != nil {
			return err
		}
		p.WriteString(glimmer15ToolExamples)
	}
	if !strings.Contains(strings.ToLower(m.Content), "reasoning strength:") {
		p.WriteString("\n\nReasoning strength: " + p.r.strength(think) + ".")
	}

	p.WriteString("\n\nUse the appropriate recipient for each message:\n\n")
	p.WriteString("- \"self\": private reasoning and tool planning.\n")
	p.WriteString("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		p.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	p.WriteString("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
	p.WriteString("\n# Valid recipients: \"self\", \"commentary\", ")
	if len(tools) > 0 {
		p.WriteString(`"[func_name] (e.g., ` + p.header(p.toolName(tools[0].Function.Name)) + `)", `)
	}
	p.WriteString(`"user".` + glimmerEndTurn)
	return nil
}

func (p *glimmerPrompt) tools(tools []api.Tool, namespaces []string) error {
	p.WriteString(glimmerToolIntro)
	object := func(fields ...any) error {
		for i := 0; i < len(fields); i += 2 {
			value, err := PythonJSON(fields[i+1], 0)
			if err != nil {
				return err
			}
			p.WriteString([]string{"{", ", "}[min(i, 1)])
			fmt.Fprintf(p, "%q: %s", fields[i], p.escape(value))
		}
		p.WriteString("}")
		return nil
	}
	for _, namespace := range namespaces {
		if err := object("name", namespace, "description", ""); err != nil {
			return err
		}
		p.WriteString("\n")
	}
	p.WriteString("// Function schemas")
	for _, tool := range tools {
		p.WriteString("\n")
		f := tool.Function
		if err := object("name", p.toolName(f.Name), "description", f.Description, "parameters", p.parameters(f.Parameters)); err != nil {
			return err
		}
	}
	return nil
}

// parameters returns a tool's schema in the order that clients usually send it,
// which the API doesn't keep. It leaves out fields that the client did.
func (p *glimmerPrompt) parameters(params api.ToolFunctionParameters) any {
	fields := orderedmap.New[string, any]()
	set := func(key string, value any, ok bool) {
		if ok {
			fields.Set(key, value)
		}
	}
	dialect, ok := params.Extra["$schema"]
	set("$schema", dialect, ok)
	set("type", params.Type, params.Type != "")
	set("properties", params.Properties, params.Properties != nil)
	set("required", params.Required, params.Required != nil)
	set("items", params.Items, params.Items != nil)
	set("$defs", params.Defs, params.Defs != nil)
	for _, key := range slices.Sorted(maps.Keys(params.Extra)) {
		fields.Set(key, params.Extra[key])
	}
	if fields.Len() == 0 {
		fields.Set("type", "object")
		fields.Set("properties", api.NewToolPropertiesMap())
	}
	if _, ok := fields.Get("additionalProperties"); !ok && p.r.v15 {
		fields.Set("additionalProperties", false)
	}
	return fields
}

const glimmerToolIntro = `In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
`

const glimmerToolExample = "\n\nHere's an example of how to call a function in the tool set:\n" +
	"(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)" + `

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>`

const glimmer15ToolExamples = "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" +
	"(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)" + `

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
