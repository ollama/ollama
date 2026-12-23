package renderers

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/types/model"
)

const (
	glimmerBOS             = "<|begin_of_text|>"
	glimmerStart           = "<|start|>"
	glimmerMessage         = "<|message|>"
	glimmerAssistant       = glimmerStart + "assistant"
	glimmerEndMessage      = "<|eom|>"
	glimmerEndTurn         = "<|eot|>"
	glimmerDefaultSystem   = "You are a helpful AI assistant."
	glimmerKnowledgeCutoff = "2026-01-04"
)

const glimmerToolDefinitionsPrefix = `In this environment you have access to a set of tools you can use to answer the user's question.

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

const glimmerToolExample = `

Here's an example of how to call a function in the tool set:
%s
to=%s

<atem:function_calls>
<atem:invoke name="%s">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>`

// ErrGlimmerMissingImage indicates that template processing discarded a
// media part, for example when overriding a system reasoning directive.
var ErrGlimmerMissingImage = errors.New("Prompt omitted an image marker.")

type GlimmerRenderer struct {
	// PreserveToolNames corresponds to the service's --preserve-tool-names.
	// Both catalog profiles qualify bare names by default.
	PreserveToolNames bool
	// TemplateKwargs holds admitted, render-only options. Reasoning effort
	// comes from Render's think argument, never the visibility setting.
	TemplateKwargs map[string]json.RawMessage
	// ImageMarker binds multipart image positions before the template runs.
	// Native messages leave it empty and retain their normal [img] syntax.
	ImageMarker  string
	missingImage bool

	v15          bool
	useImgTags   bool
	currentDate  string
	imageOffsets map[int][]int
}

// NewGlimmerRenderer returns a request-local renderer for service template
// options that are not part of the generic Renderer interface.
func NewGlimmerRenderer(profile string) (*GlimmerRenderer, error) {
	r, ok := rendererForName(profile).(*GlimmerRenderer)
	if !ok {
		return nil, fmt.Errorf("unknown Glimmer renderer %q", profile)
	}
	return r, nil
}

func (r *GlimmerRenderer) LeadingBOS() string {
	// Keep the native renderer BOS. The server handles it separately when
	// the tokenizer supplies BOS, as Muse does before sending its prompt.
	return glimmerBOS
}

// An Ollama boolean controls visibility, not the generation effort. Keep an
// omitted effort distinct from an explicit high for the 1.0 system template.
func (r *GlimmerRenderer) reasoningStrength(think *api.ThinkValue) (string, error) {
	if r.v15 {
		if !think.IsString() {
			return "512", nil
		}
		switch think.String() {
		case "low":
			return "8", nil
		case "medium":
			return "32", nil
		case "high":
			return "256", nil
		case "xhigh":
			return "512", nil
		}
		return "", fmt.Errorf("Expected reasoning effort low, medium, high or xhigh")
	}
	if !think.IsString() {
		return "", nil
	}
	switch think.String() {
	case "low", "medium", "high":
		return think.String(), nil
	}
	return "", fmt.Errorf("Muse reasoning effort must be one of low, medium, high")
}

var glimmerSystemReasoningReplacer = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

func glimmerNormalizeSystemReasoning(content string) string {
	return glimmerSystemReasoningReplacer.Replace(content)
}

// The bundled 1.0 template uses Python splitlines(), and only rejoins the
// lines (normalizing line endings) if it actually found a directive.
var glimmerLineBreak = regexp.MustCompile(`\r\n|[\n\r\v\f\x1c-\x1e\x{85}\x{2028}\x{2029}]`)

func glimmerSystemInstructions(content string, override bool) (string, bool) {
	lines := glimmerLineBreak.Split(content, -1)
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	kept := lines[:0]
	changed := false
	for _, line := range lines {
		meta := strings.ToLower(strings.TrimLeftFunc(line, func(r rune) bool { return unicode.IsSpace(r) || r == '\x1f' }))
		if strings.HasPrefix(meta, "reasoning strength:") || strings.HasPrefix(meta, "reasoning effort:") {
			changed = true
			if override {
				continue
			}
			_, suffix, _ := strings.Cut(line, ":")
			line = "Reasoning strength:" + suffix
		}
		kept = append(kept, line)
	}
	if !changed {
		return content, false
	}
	return strings.Join(kept, "\n"), !override
}

func glimmerNamespace(name string) string {
	if namespace, _, ok := strings.Cut(name, "."); ok {
		return namespace
	}
	return ""
}

func glimmerNamespaces(tools []api.Tool) []string {
	seen := make(map[string]bool)
	var namespaces []string
	for _, tool := range tools {
		namespace := glimmerNamespace(tool.Function.Name)
		if !seen[namespace] {
			seen[namespace] = true
			namespaces = append(namespaces, namespace)
		}
	}
	return namespaces
}

func (r *GlimmerRenderer) writeToolDefinitions(sb *strings.Builder, tools []api.Tool) error {
	sb.WriteString(glimmerToolDefinitionsPrefix)
	var descriptions map[string]json.RawMessage
	namespaces := []string{""}
	if !r.v15 {
		namespaces = glimmerNamespaces(tools)
		if raw := r.TemplateKwargs["tool_namespace_descriptions"]; raw != nil {
			if err := json.Unmarshal(raw, &descriptions); err != nil {
				return err
			}
		}
	}
	for _, namespace := range namespaces {
		name, _ := pythonScalar(namespace)
		description := `""`
		if raw := descriptions[namespace]; raw != nil {
			value, err := glimmerJSON(raw, false)
			if err != nil {
				return err
			}
			description = value
		}
		fmt.Fprintf(sb, "{\"name\": %s, \"description\": %s}\n", name, description)
	}

	sb.WriteString("// Function schemas")
	for _, tool := range tools {
		name, _ := pythonScalar(tool.Function.Name)
		deferred := r.v15 && tool.Function.DeferLoading
		description, err := r.toolDescription(tool.Function, deferred)
		if err != nil {
			return err
		}
		sb.WriteString("\n{\"name\": ")
		sb.WriteString(r.escape(name))
		sb.WriteString(`, "description": `)
		sb.WriteString(r.escape(description))
		if deferred {
			sb.WriteString(`, "defer_loading": true}`)
			continue
		}
		parameters, err := r.toolParameters(tool.Function.Parameters)
		if err != nil {
			return err
		}
		sb.WriteString(`, "parameters": `)
		sb.WriteString(r.escape(parameters))
		sb.WriteByte('}')
	}
	if r.v15 {
		sb.WriteString(glimmer15ToolSuffix)
	} else {
		var note string
		name := "example_function_name"
		if len(namespaces) != 1 || namespaces[0] != "" {
			note = "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n"
			name = "example_tool_name.example_function_name"
		}
		fmt.Fprintf(sb, glimmerToolExample, note, name, name)
	}
	return nil
}

func writeGlimmerSystemMeta(sb *strings.Builder, tools []api.Tool) {
	sb.WriteString(`# Valid recipients: "self"`)
	seen := make(map[string]bool)
	for _, tool := range tools {
		name := tool.Function.Name
		if ns := glimmerNamespace(name); ns != "" {
			name = ns + ".*"
		}
		if !seen[name] {
			seen[name] = true
			quoted, _ := pythonScalar(name)
			sb.WriteString(", ")
			sb.WriteString(quoted)
		}
	}
	sb.WriteString(`, "user".`)
}

// Only 1.5 distinguishes absent dates from explicit null or empty values.
func (r *GlimmerRenderer) writeDates(sb *strings.Builder) error {
	date := r.currentDate
	if date == "" {
		date = time.Now().Format(time.DateOnly)
	}
	key, cutoff, sep := "knowledge_cutoff", glimmerKnowledgeCutoff, "\n"
	if r.v15 {
		key, cutoff, sep = "cutoff_date", "2026-02-28", "\n\n"
	}
	if raw, ok := r.TemplateKwargs[key]; ok {
		var value *string
		if err := json.Unmarshal(raw, &value); err != nil {
			return err
		}
		if value != nil && (r.v15 || *value != "") {
			cutoff = *value
		} else if r.v15 {
			cutoff = "None"
		}
	}
	if raw, ok := r.TemplateKwargs["current_date"]; ok {
		var value string
		if err := json.Unmarshal(raw, &value); err != nil {
			return err
		}
		if r.v15 || value != "" {
			date = value
		}
	}
	sb.WriteString(sep + "Knowledge cutoff: " + cutoff + ".")
	if date != "" {
		sb.WriteString(sep + "Current date: " + date + ".")
	}
	return nil
}

func (r *GlimmerRenderer) writeSystem(sb *strings.Builder, content string, imageCount int, tools []api.Tool, strength string, defaultSystem bool) error {
	var declared bool
	if defaultSystem {
		content = glimmerDefaultSystem
	} else {
		content, declared = glimmerSystemInstructions(content, strength != "")
	}
	writeGlimmerMessageStart(sb, "system")
	r.writeContent(sb, content, 0, imageCount)
	if defaultSystem {
		if err := r.writeDates(sb); err != nil {
			return err
		}
	}
	if !declared {
		if strength == "" {
			strength = "high"
		}
		sb.WriteString("\n\nReasoning strength: ")
		sb.WriteString(strength)
		sb.WriteByte('.')
	}
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		if err := r.writeToolDefinitions(sb, tools); err != nil {
			return err
		}
	}
	sb.WriteString("\n\n")
	writeGlimmerSystemMeta(sb, tools)
	sb.WriteString(glimmerEndTurn)
	return nil
}

func writeGlimmerMessageStart(sb *strings.Builder, header string) {
	sb.WriteString(glimmerStart)
	sb.WriteString(header)
	sb.WriteString(glimmerMessage)
}

func (r *GlimmerRenderer) writeMessage(sb *strings.Builder, header, content, end string, first, count int) {
	writeGlimmerMessageStart(sb, header)
	r.writeContent(sb, content, first, count)
	sb.WriteString(end)
}

func (r *GlimmerRenderer) writeATEM(sb *strings.Builder, call api.ToolCall) error {
	sb.WriteString("<atem:function_calls>\n<atem:invoke name=\"")
	sb.WriteString(r.attribute(call.Function.Name))
	sb.WriteString("\">\n")
	args, err := toolargs.RenderOrderedValues(&call.Function.Arguments)
	if err != nil {
		return err
	}
	for name, value := range args.All() {
		sb.WriteString("<atem:parameter name=\"")
		sb.WriteString(r.attribute(name))
		sb.WriteString("\">")
		// Strings are literal ATEM bodies, while containers use tojson. The
		// same scalar formatter also gives Python's spelling of numbers.
		var text string
		if len(value) > 0 && value[0] == '"' {
			if err := json.Unmarshal(value, &text); err != nil {
				return err
			}
		} else {
			text, err = glimmerJSON(value, false)
			if err != nil {
				return err
			}
		}
		sb.WriteString(r.escape(text))
		sb.WriteString("</atem:parameter>\n")
	}
	sb.WriteString("</atem:invoke>\n</atem:function_calls>")
	return nil
}

func (r *GlimmerRenderer) renderContent(message glimmerHistoryMessage) string {
	content := r.escape(message.Content)
	if len(message.Images) == 0 || r.ImageMarker != "" {
		return content
	}
	if r.useImgTags {
		tagged, _ := insertImageTags(content, len(message.Images), message.firstImage)
		return tagged
	}

	// Standalone template callers use patch tokens, not runner tags. An
	// explicit image part belongs in place, with no extra separator.
	const patch = "<|patch|>"
	var prefix strings.Builder
	for i := range message.Images {
		tag := fmt.Sprintf("[img-%d]", message.firstImage+i)
		switch {
		case strings.Contains(content, tag):
			content = strings.ReplaceAll(content, tag, patch)
		case strings.Contains(content, "[img]"):
			content = strings.Replace(content, "[img]", patch, 1)
		default:
			prefix.WriteString(patch)
		}
	}
	return prefix.String() + content
}

func (r GlimmerRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	return r.render(messages, tools, think, true)
}

// GenerationPreamble verifies the native prompt against a render of the same
// inputs without a generation suffix. An empty, verified preamble is distinct
// from an unknown boundary (e.g. multiple assistant headers).
func (r GlimmerRenderer) GenerationPreamble(prompt string, messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, bool) {
	if r.imageOffsets != nil {
		r.imageOffsets = make(map[int][]int)
	}
	base, err := r.render(messages, tools, think, false)
	if err != nil {
		return "", false
	}
	suffix, ok := strings.CutPrefix(prompt, base)
	if !ok {
		return "", false
	}
	preamble, ok := strings.CutPrefix(suffix, glimmerAssistant)
	if !ok || strings.Contains(preamble, glimmerAssistant) {
		return "", false
	}
	return preamble, true
}

func (r GlimmerRenderer) render(messages []api.Message, tools []api.Tool, think *api.ThinkValue, generation bool) (string, error) {
	// Keep the offset map local to this render when the caller only takes a string.
	stringOnly := r.useImgTags && r.imageOffsets == nil
	if stringOnly {
		r.imageOffsets = make(map[int][]int)
	}
	var sb strings.Builder
	sb.WriteString(glimmerBOS)

	strength, err := r.reasoningStrength(think)
	if err != nil {
		return "", err
	}
	tools, err = r.promptTools(tools)
	if err != nil {
		return "", err
	}
	history, err := r.history(messages)
	if err != nil {
		return "", err
	}
	var instructions string
	imageOffset := 0
	hasInstructions := len(history) > 0 && (history[0].Role == "system" || history[0].Role == "developer")
	if hasInstructions {
		instructions = r.renderContent(history[0])
		imageOffset = len(history[0].Images)
		history = history[1:]
	}
	if r.v15 {
		err = r.writeSystem15(&sb, instructions, imageOffset, tools, strength)
	} else {
		err = r.writeSystem(&sb, instructions, imageOffset, tools, strength, !hasInstructions)
	}
	if err != nil {
		return "", err
	}

	for i, message := range history {
		first := message.firstImage
		content := r.renderContent(message)
		writeMessage := func(header, end string) {
			r.writeMessage(&sb, header, content, end, first, len(message.Images))
		}

		endToken := glimmerEndTurn
		if i+1 < len(history) && history[i+1].Role == message.Role {
			endToken = glimmerEndMessage
		}

		switch message.Role {
		case "system", "developer":
			role := message.Role
			if !r.v15 {
				role = "system"
			}
			writeMessage(role, glimmerEndTurn)
		case "user":
			writeMessage("user", glimmerEndTurn)
		case "tool":
			name := message.ToolName
			if r.v15 && name == "" {
				return "", fmt.Errorf("Invalid chat template input: tool message has no name and no matching tool_call_id")
			}
			writeGlimmerMessageStart(&sb, "tool "+r.header(name))
			sb.WriteString(`<tool_output name="`)
			sb.WriteString(r.attribute(name))
			sb.WriteString("\">\n")
			r.writeContent(&sb, content, first, len(message.Images))
			sb.WriteString("\n</tool_output>")
			sb.WriteString(glimmerEndTurn)
		case "assistant":
			if message.Thinking != "" {
				r.writeMessage(&sb, "assistant to=self", r.escape(message.Thinking), glimmerEndMessage, 0, 0)
			}
			if len(message.ToolCalls) > 0 {
				if content != "" {
					header := "assistant to=user"
					if r.v15 {
						header = "assistant to=commentary"
					}
					writeMessage(header, glimmerEndMessage)
				}
				for j, call := range message.ToolCalls {
					writeGlimmerMessageStart(&sb, "assistant to="+r.header(call.Function.Name))
					if err := r.writeATEM(&sb, call); err != nil {
						return "", err
					}
					if j+1 == len(message.ToolCalls) {
						sb.WriteString(endToken)
					} else {
						sb.WriteString(glimmerEndMessage)
					}
				}
			} else if !r.v15 || content != "" || message.Thinking == "" {
				writeMessage("assistant to=user", glimmerEndTurn)
			}
		}
	}

	if r.missingImage {
		return "", ErrGlimmerMissingImage
	}
	if generation {
		sb.WriteString(glimmerAssistant)
	}
	if stringOnly && len(r.imageOffsets) != 0 {
		return r.escapeLiteralImageTags(sb.String()), nil
	}
	return sb.String(), nil
}

func (r *GlimmerRenderer) Thinking() *model.Thinking {
	if r.v15 {
		return &model.Thinking{Values: []any{false, "low", "medium", "high", "xhigh"}, Default: "xhigh"}
	}
	return &model.Thinking{
		Values:   []any{false, "none", "low", "medium", "high"},
		Default:  "high",
		Disabled: []string{"none"},
	}
}
