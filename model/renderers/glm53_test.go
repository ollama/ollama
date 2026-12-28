package renderers

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolsearch"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/tokenizer"
)

func TestGLM53ToolDefinitionKeepsPropertyOrder(t *testing.T) {
	var tool api.Tool
	const definition = `{"name": "lookup", "description": "Inventory", "parameters": {"type": "object", "required": ["sku"], "properties": {"sku": {"type": "string"}, "aisle": {"type": "integer"}}}}`
	if err := json.Unmarshal([]byte(`{"type":"function","function":`+strings.Replace(definition, `"name":`, `"strict": true, "name":`, 1)+`}`), &tool); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"glm-5.3", "glm-5.3-flash"} {
		t.Run(name, func(t *testing.T) {
			prompt, err := RenderWithRenderer(name, nil, []api.Tool{tool}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(prompt, "<tools>\n"+definition+"\n</tools>") {
				t.Fatalf("prompt did not preserve tool property order: %q", prompt)
			}
			changed := tool
			changed.Function.Name = "lookup_now"
			prompt, err = RenderWithRenderer(name, nil, []api.Tool{changed}, nil)
			if err != nil || !strings.Contains(prompt, `"name": "lookup_now"`) {
				t.Fatalf("rendered tool stayed stale after an edit: %q, %v", prompt, err)
			}
		})
	}
}

func TestGLM53PublisherTemplates(t *testing.T) {
	// The saved prompts come from these publisher revisions:
	// zai-org/GLM-5.3-BF16@abf42e6c0e53bc29a875511301e7b7fcd220315b
	// zai-org/GLM-5.3-Flash-BF16@f9fed3bbc82291073373d67452e9f25317ef7577
	// VERIFY_JINJA2=1 rerenders them. GLM53_TOKENIZER_JSON also checks
	// their token IDs against the shared publisher tokenizer.
	data, err := os.ReadFile("testdata/glm53_publisher_prompts.json")
	if err != nil {
		t.Fatal(err)
	}
	var prompts map[string]map[string]string
	if err := json.Unmarshal(data, &prompts); err != nil {
		t.Fatal(err)
	}
	verifyJinja := os.Getenv("VERIFY_JINJA2") != ""
	for _, model := range []struct{ name, filename, digest string }{
		{"glm-5.3", "glm53_chat_template.jinja", "0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24"},
		{"glm-5.3-flash", "glm53_flash_chat_template.jinja", "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"},
	} {
		t.Run(model.name, func(t *testing.T) {
			path, err := filepath.Abs(filepath.Join("testdata", model.filename))
			if err != nil {
				t.Fatal(err)
			}
			readGLMFixture(t, path, model.digest)
			t.Run("parity", func(t *testing.T) {
				testGLM53PromptParity(t, model.name, path, prompts[model.name], verifyJinja)
			})
			if verifyJinja {
				t.Run("publisher_only", func(t *testing.T) {
					testGLM53PublisherOnly(t, path, model.name == "glm-5.3-flash")
				})
			}
		})
	}
}

func TestGLM53FlashImageMarkerAndLowestEffort(t *testing.T) {
	messages := []api.Message{{Role: "developer", Content: "Be concise."}, {Role: "user", Content: "Look [img] and compare [img].", Images: []api.ImageData{{1}, {2}}}}
	const prefix = "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>Be concise.<|user|>"
	const suffix = ".<|assistant|><think>"
	const image = "<|begin_of_image|><|image|><|end_of_image|>"
	for _, tc := range []struct {
		name string
		tags bool
		want string
	}{
		{"publisher", false, prefix + "Look " + image + " and compare " + image + suffix},
		{"runner", true, prefix + "Look [img-0] and compare [img-1]" + suffix},
	} {
		t.Run(tc.name, func(t *testing.T) {
			renderer := glm53Renderer{vision: true, imageTags: tc.tags}
			got, err := renderer.Render(messages, nil, &api.ThinkValue{Value: false})
			if err != nil || got != tc.want {
				t.Fatalf("renderer = %q, %v, want %q", got, err, tc.want)
			}
		})
	}
}

type glmJinjaInput struct {
	Messages         any             `json:"messages"`
	Tools            json.RawMessage `json:"tools,omitempty"`
	Effort           string          `json:"reasoning_effort,omitempty"`
	GenerationPrompt bool            `json:"add_generation_prompt"`
	ClearThinking    *bool           `json:"clear_thinking,omitempty"`
	EnableThinking   *bool           `json:"enable_thinking,omitempty"`
}

type glmJinjaOutput struct {
	Prompt string  `json:"prompt"`
	IDs    []int32 `json:"ids"`
	Error  string  `json:"error"`
}

type glm53ParityCase struct {
	label    string
	messages []api.Message
	tools    json.RawMessage
	think    any
	// Override the mechanical mapping for publisher content blocks.
	publisherMessages json.RawMessage
	flashOnly         bool
}

func glm53ParityCases(t *testing.T) []glm53ParityCase {
	t.Helper()
	const tools = `[
	 {"type":"function","function":{"strict":true,"description":"Lookup <東京> & coast","parameters":{"properties":{"z":{"description":"Last alphabetically","type":"string"},"x":{"type":"object","properties":{"β":{"type":"number"},"a":{"type":["null","boolean"]}}}},"required":["z"],"type":"object","additionalProperties":false},"name":"lookup","x-vendor":{"z":1e-6,"a":true}}},
	 {"type":"function","function":{"name":"time","defer_loading":false,"parameters":{"type":"object","properties":{}}}},
	 {"type":"function","function":{"name":"list","description":"","parameters":{"type":"object","properties":{}},"strict":false}}
	]`
	var call api.ToolCall
	if err := json.Unmarshal([]byte(`{"id":"b","function":{"name":"lookup","arguments":{"z":" \n東京 & <literal> \\\" \t ","empty":"","x":{"z":[[1,2],{"β":0.000012,"a":null}],"a":false},"list":[null,true,"x"],"flag":false,"missing":null,"count":-17,"fraction":1e-7}}}`), &call); err != nil {
		t.Fatal(err)
	}
	withID := func(id, name string) api.ToolCall {
		return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name}}
	}
	reply := func(id, content string) api.Message {
		return api.Message{Role: "tool", ToolCallID: id, Content: content}
	}
	user := api.Message{Role: "user", Content: " Weather in 東京? \n"}
	system := api.Message{Role: "system", Content: "  Keep\n whitespace. "}
	answer := api.Message{Role: "assistant", Content: " \tCheck.  ", Thinking: "  Preserve this.\n", ToolCalls: []api.ToolCall{call, withID("B", "time"), withID("a", "list")}}
	rb, rB, ra := reply("b", "lowercase b"), reply("B", ""), reply("a", "a\n<&> ")
	replayed := func(calls ...api.ToolCall) api.Message {
		return api.Message{Role: "assistant", ToolCalls: calls}
	}
	cases := []glm53ParityCase{
		{label: "no messages"},
		{label: "empty tools", tools: json.RawMessage(`[]`), messages: []api.Message{user}},
		{label: "user default MAX", messages: []api.Message{user}},
		{label: "system only", messages: []api.Message{system}},
		{label: "first and later system", messages: []api.Message{system, user, {Role: "assistant", Content: " answer "}, {Role: "system", Content: "Restate."}, user}},
		{label: "unknown role is ignored", messages: []api.Message{system, {Role: "custom", Content: "Unavailable role"}, user}},
		{label: "omitted think after a tool", messages: []api.Message{user, answer, rb}, tools: json.RawMessage(tools)},
		{label: "low effort", messages: []api.Message{user}, think: "low"},
		{label: "high effort", messages: []api.Message{system, user}, think: "high"},
		{label: "max effort", messages: []api.Message{user}, think: "max"},
		{label: "unknown effort falls back", messages: []api.Message{user}, think: "other"},
		{label: "explicit true defaults to max", messages: []api.Message{user}, think: true},
		{label: "explicit false maps to low", messages: []api.Message{user}, think: false},
		{label: "explicit thinking and tool calls end with assistant", messages: []api.Message{user, answer}, tools: json.RawMessage(tools)},
		{label: "typed tool declarations with ordered properties", messages: []api.Message{system, user}, tools: json.RawMessage(tools)},
		{label: "present thinking takes precedence over legacy tags", messages: []api.Message{{Role: "assistant", Thinking: "explicit", Content: "<think>literal</think>answer"}, user}},
		{label: "legacy thinking uses last opening and closing", messages: []api.Message{{Role: "assistant", Content: "prefix<think>discard<think> keep </think>discard</think> final "}, user}},
		{label: "legacy thinking without an opening tag", messages: []api.Message{{Role: "assistant", Content: "plain text</think> final "}}},
		{label: "missing and whitespace-only content", messages: []api.Message{{Role: "assistant", Content: " \t\n"}, {Role: "assistant", Thinking: "next "}, {Role: "assistant"}}},
		{label: "python whitespace and partial delimiters", messages: []api.Message{{Role: "assistant", Content: "\u001c\u0085 visible \u001f"}, {Role: "user", Content: "<|user|><|ass<|assistant|><think><tool_call><arg_ke<arg_key>"}}},
		{label: "historical reasoning remains after another user", messages: []api.Message{user, answer, rb, user}, tools: json.RawMessage(tools)},
		{label: "empty tool result as first message", messages: []api.Message{reply("", ""), user}},
		{label: "already formatted result stays literal", messages: []api.Message{answer, reply("b", " <tool_response>ready</tool_response>\n")}},
		{label: "parallel results sort by case-sensitive call IDs", messages: []api.Message{user, answer, ra, rB, rb}, tools: json.RawMessage(tools), think: "high"},
		{label: "proper subset sorts across missing results", messages: []api.Message{user, answer, ra, rb}},
		{label: "multiple tool blocks adjacent to a new assistant", messages: []api.Message{user, answer, ra, rb, replayed(withID("later", "time")), reply("later", "second observation"), user}},
		{label: "tool block follows user instead of old calls", messages: []api.Message{answer, user, ra, rb}},
		{label: "tool block follows assistant without calls", messages: []api.Message{answer, {Role: "assistant", Content: "done"}, ra, rb}},
		{label: "missing result ID preserves order", messages: []api.Message{answer, ra, reply("", "missing"), rb}},
		{label: "unknown result ID preserves order", messages: []api.Message{answer, ra, reply("other", "unknown"), rb}},
		{label: "duplicate result ID preserves order", messages: []api.Message{answer, ra, rb, reply("a", "duplicate")}},
		{label: "missing call ID preserves order", messages: []api.Message{replayed(withID("b", "lookup"), withID("", "time"), withID("a", "list")), ra, rb}},
		{label: "duplicate call ID preserves order", messages: []api.Message{replayed(withID("b", "lookup"), withID("b", "time"), withID("a", "list")), ra, rb}},
		{
			label: "system image, image-only user and multiple inline user images", flashOnly: true,
			messages: []api.Message{
				{Role: "system", Content: "Instructions", Images: []api.ImageData{{1}}},
				{Role: "user", Images: []api.ImageData{{2}}},
				{Role: "user", Content: "Compare [img] and [img-3].", Images: []api.ImageData{{3}, {4}}},
			},
			publisherMessages: json.RawMessage(`[
			 {"role":"system","content":[{"type":"image"},{"type":"text","text":"Instructions"}]},
			 {"role":"user","content":[{"type":"image_url"}]},
			 {"role":"user","content":[{"type":"text","text":"Compare "},{"type":"image"},{"type":"text","text":" and "},{"type":"image_url"},{"type":"text","text":"."}]}
			]`),
		},
		{
			label: "assistant image content is stripped at the outside only", flashOnly: true,
			messages: []api.Message{{Role: "assistant", Thinking: "keep", Content: "  [img] description  ", Images: []api.ImageData{{1}}}},
			publisherMessages: json.RawMessage(`[
			 {"role":"assistant","reasoning_content":"keep","content":[{"type":"text","text":"  "},{"type":"image"},{"type":"text","text":" description  "}]}
			]`),
		},
		{
			label: "parallel image results sort with text and distinct IDs", flashOnly: true,
			messages: []api.Message{
				user, replayed(withID("b", "lookup"), withID("a", "list")),
				{Role: "tool", ToolCallID: "a", Content: "Map [img-0]!", Images: []api.ImageData{{1}}},
				{Role: "tool", ToolCallID: "b", Content: "Chart", Images: []api.ImageData{{2}}},
				{Role: "user", Content: "Compare [img].", Images: []api.ImageData{{3}}},
			},
			publisherMessages: json.RawMessage(`[
			 {"role":"user","content":" Weather in 東京? \n"},
			 {"role":"assistant","tool_calls":[{"id":"b","function":{"name":"lookup","arguments":{}}},{"id":"a","function":{"name":"list","arguments":{}}}]},
			 {"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"Map "},{"type":"image"},{"type":"text","text":"!"}]},
			 {"role":"tool","tool_call_id":"b","content":[{"type":"image"},{"type":"text","text":"Chart"}]},
			 {"role":"user","content":[{"type":"text","text":"Compare "},{"type":"image"},{"type":"text","text":"."}]}
			]`),
		},
	}
	frozen, err := os.ReadFile("testdata/glm53_tool_trajectory.json")
	if err != nil {
		t.Fatal(err)
	}
	request := struct {
		Messages json.RawMessage `json:"messages"`
		Tools    json.RawMessage `json:"tools"`
	}{}
	if err := json.Unmarshal(frozen, &request); err != nil {
		t.Fatal(err)
	}
	var history []api.Message
	if err := json.Unmarshal(request.Messages, &history); err != nil {
		t.Fatal(err)
	}
	cases = append(cases, glm53ParityCase{
		label: "frozen BF16 tool transcript through native schema", messages: history,
		publisherMessages: request.Messages, tools: request.Tools,
	})
	const nativeArguments = `[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":{"payload":{"z":9007199254740993,"a":1.0,"nested":[{"b":null,"a":false}]},"count":1.0}}}]}]`
	var preciseHistory []api.Message
	if err := json.Unmarshal([]byte(nativeArguments), &preciseHistory); err != nil {
		t.Fatal(err)
	}
	cases = append(cases, glm53ParityCase{
		label: "native tool history keeps nested order and numeric precision", messages: preciseHistory,
		publisherMessages: json.RawMessage(nativeArguments),
	})
	var editedHistory []api.Message
	if err := json.Unmarshal([]byte(nativeArguments), &editedHistory); err != nil {
		t.Fatal(err)
	}
	payload, _ := editedHistory[0].ToolCalls[0].Function.Arguments.Get("payload")
	fields := payload.(map[string]any)
	fields["a"] = 2
	fields["extra"] = "inserted"
	editedArguments := strings.Replace(nativeArguments, `"a":1.0,"nested":[{"b":null,"a":false}]`, `"a":2,"nested":[{"b":null,"a":false}],"extra":"inserted"`, 1)
	cases = append(cases, glm53ParityCase{
		label: "edited nested argument keeps unchanged values and recorded order", messages: editedHistory,
		publisherMessages: json.RawMessage(editedArguments),
	})
	cases = append(cases, glm53ParsedToolHistory(t))
	return cases
}

func glm53ParsedToolHistory(t *testing.T) glm53ParityCase {
	t.Helper()
	const payload = `{"z":9007199254740993,"nested":{"β":1.0,"a":false}}`
	const tools = `[
	 {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"payload":{"type":"object"},"label":{"type":"string"}," bin ":{"type":"string"}}}}},
	 {"type":"function","function":{"name":"clock","parameters":{"type":"object"}}}
	]`
	var declarations []api.Tool
	if err := json.Unmarshal([]byte(tools), &declarations); err != nil {
		t.Fatal(err)
	}
	parser := parsers.ParserForName("glm-5.3")
	parser.Init(declarations, nil, nil)
	chunks := []string{
		" Compare 東京. \n</thi", "nk>Checking.<tool_ca", "ll>lookup<arg_key>payload</arg_key><arg_val",
		`ue>` + payload + `</arg_value>`,
		"<arg_key>label</arg_key><arg_value>\nnull\n</arg_value><arg_ke",
		"y> bin </arg_key><arg_value>null</arg_value></tool_ca", "ll><tool_call>clock</tool_call>",
	}
	var content, thinking strings.Builder
	var calls []api.ToolCall
	for i, chunk := range chunks {
		text, reasoning, parsed, err := parser.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatal(err)
		}
		content.WriteString(text)
		thinking.WriteString(reasoning)
		calls = append(calls, parsed...)
	}
	if len(calls) != 2 {
		t.Fatalf("expected two streamed tool calls, got %v", calls)
	}
	calls[0].ID, calls[1].ID = "lookup-call", "clock-call"
	// Chat Completions serializes function arguments as JSON strings. Exercise
	// that wire round trip before using the assistant output as history.
	chat, err := openai.FromChatRequest(openai.ChatCompletionRequest{
		Messages: []openai.Message{
			{Role: "user", Content: "Find it."},
			{Role: "assistant", Content: content.String(), Reasoning: thinking.String(), ToolCalls: openai.ToToolCalls(calls)},
			{Role: "tool", ToolCallID: "clock-call", Content: "07:15"},
			{Role: "tool", ToolCallID: "lookup-call", Content: "Found it."},
		},
		Tools: declarations,
	})
	if err != nil {
		t.Fatal(err)
	}
	return glm53ParityCase{
		label: "streamed calls round trip through Chat Completions and tool results", messages: chat.Messages,
		tools: json.RawMessage(tools),
		publisherMessages: json.RawMessage(`[
		 {"role":"user","content":"Find it."},
		 {"role":"assistant","reasoning_content":" Compare 東京. \n","content":"Checking.","tool_calls":[
		  {"id":"lookup-call","function":{"name":"lookup","arguments":{"payload":` + payload + `,"label":"\nnull\n"," bin ":"null"}}},
		  {"id":"clock-call","function":{"name":"clock","arguments":{}}}
		 ]},
		 {"role":"tool","tool_call_id":"clock-call","content":"07:15"},
		 {"role":"tool","tool_call_id":"lookup-call","content":"Found it."}
		]`),
	}
}

func testGLM53PromptParity(t *testing.T, name, path string, prompts map[string]string, verifyJinja bool) {
	t.Helper()
	flash := name == "glm-5.3-flash"
	var cases []glm53ParityCase
	var input []glmJinjaInput
	for _, tc := range glm53ParityCases(t) {
		if tc.flashOnly && !flash {
			continue
		}
		cases = append(cases, tc)
		if !verifyJinja {
			continue
		}
		var messages any = tc.messages
		if tc.messages == nil {
			messages = []api.Message{}
		}
		if tc.publisherMessages != nil {
			messages = tc.publisherMessages
		}
		effort, _ := tc.think.(string)
		if tc.think == false {
			effort = "low"
		}
		// Jinja receives the schema that the public Chat types can express.
		// These types retain property order and serialize known schema fields.
		var tools json.RawMessage
		if tc.tools != nil {
			var declarations api.Tools
			if err := json.Unmarshal(tc.tools, &declarations); err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(declarations)
			if err != nil {
				t.Fatal(err)
			}
			tools = data
		}
		input = append(input, glmJinjaInput{Messages: messages, Tools: tools, Effort: effort, GenerationPrompt: true})
	}
	if len(prompts) != len(cases) {
		t.Fatalf("have %d publisher prompts for %d parity cases", len(prompts), len(cases))
	}
	tokenizerPath := os.Getenv("GLM53_TOKENIZER_JSON")
	var tok *tokenizer.Tokenizer
	if verifyJinja && tokenizerPath != "" {
		var err error
		tokenizerPath, err = filepath.Abs(tokenizerPath)
		if err != nil {
			t.Fatal(err)
		}
		const digest = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
		tok, err = tokenizer.LoadFromBytes(readGLMFixture(t, tokenizerPath, digest))
		if err != nil {
			t.Fatal(err)
		}
	}

	var publisher []glmJinjaOutput
	if verifyJinja {
		publisher = runGLMPublisherTemplate(t, path, tokenizerPath, input)
	}
	for i, tc := range cases {
		t.Run(tc.label, func(t *testing.T) {
			want, ok := prompts[tc.label]
			if !ok {
				t.Fatalf("missing publisher prompt for %q", tc.label)
			}
			var tools api.Tools
			if tc.tools != nil {
				if err := json.Unmarshal(tc.tools, &tools); err != nil {
					t.Fatal(err)
				}
			}
			var think *api.ThinkValue
			if tc.think != nil {
				think = &api.ThinkValue{Value: tc.think}
			}
			renderer := glm53Renderer{vision: flash}
			got, err := renderer.Render(tc.messages, tools, think)
			if err != nil {
				t.Fatal(err)
			}
			if got != want {
				t.Fatalf("renderer differs from publisher\ngot  %q\nwant %q", got, want)
			}
			if verifyJinja {
				if publisher[i].Error != "" {
					t.Fatalf("publisher template: %s", publisher[i].Error)
				}
				if publisher[i].Prompt != want {
					t.Fatalf("saved prompt differs from the live publisher\ngot  %q\nwant %q", want, publisher[i].Prompt)
				}
			}
			if tok != nil {
				if ids := tok.Encode(got, false); !slices.Equal(ids, publisher[i].IDs) {
					t.Fatalf("MLX tokenizer differs from publisher\ngot  %v\nwant %v", ids, publisher[i].IDs)
				}
			}
		})
	}
}

func runGLMPublisherTemplate(t *testing.T, path, tokenizerPath string, cases []glmJinjaInput) []glmJinjaOutput {
	t.Helper()
	data, err := json.Marshal(cases)
	if err != nil {
		t.Fatal(err)
	}
	const script = `
import json
import sys
from pathlib import Path
from transformers.utils.chat_template_utils import _compile_jinja_template

template = _compile_jinja_template(Path(sys.argv[1]).read_text())
tokenizer = None
if sys.argv[2]:
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(sys.argv[2])

outputs = []
for payload in json.load(sys.stdin):
    for message in payload["messages"]:
        if "thinking" in message:
            message["reasoning_content"] = message.pop("thinking")
    try:
        prompt = template.render(**payload)
        result = {"prompt": prompt}
        if tokenizer:
            result["ids"] = tokenizer.encode(prompt, add_special_tokens=False).ids
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    outputs.append(result)
json.dump(outputs, sys.stdout, ensure_ascii=False)
`
	command := qwen38PythonCommand(t, "-c", script, path, tokenizerPath)
	command.Stdin = bytes.NewReader(data)
	var stderr bytes.Buffer
	command.Stderr = &stderr
	out, err := command.Output()
	if err != nil {
		t.Fatalf("publisher Jinja failed: %v\n%s", err, &stderr)
	}
	var result []glmJinjaOutput
	if err := json.Unmarshal(out, &result); err != nil {
		t.Fatal(err)
	}
	if len(result) != len(cases) {
		t.Fatalf("publisher rendered %d cases, want %d", len(result), len(cases))
	}
	return result
}

func TestGLM53FlashOrderedToolImagesKeepRequestIDs(t *testing.T) {
	messages := []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{
			{ID: "a", Function: api.ToolCallFunction{Name: "first"}},
			{ID: "b", Function: api.ToolCallFunction{Name: "second"}},
		}},
		{Role: "tool", ToolCallID: "b", Content: "Second [img-0].", Images: []api.ImageData{{1}}},
		{
			Role: "tool", ToolCallID: "a", Content: "First[img].", Images: []api.ImageData{{2}},
		},
		{Role: "user", Content: "Later [img].", Images: []api.ImageData{{3}}},
	}
	const want = "[gMASK]<sop><|system|>Reasoning Effort: Max<|assistant|><think></think>" +
		"<tool_call>first</tool_call><tool_call>second</tool_call><|observation|>" +
		"<tool_response>First[img-1].</tool_response><tool_response>Second [img-0].</tool_response>" +
		"<|user|>Later [img-2].<|assistant|><think>"
	renderer := glm53Renderer{vision: true, imageTags: true}
	got, err := renderer.Render(messages, nil, nil)
	if err != nil || got != want {
		t.Fatalf("renderer = %q, %v, want %q", got, err, want)
	}
}

// A search result and an unrelated synthetic call can share a turn. Discovery
// must leave the already-rendered prefix and the other result intact.
func TestToolSearchReplay(t *testing.T) {
	const definitions = `[{"type":"function","name":"workspace.edit","parameters":{"type":"object","properties":{"updates":{"type":"array"}}}}]`
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "tool_search"}}}
	messages := []api.Message{
		{Role: "user", Content: "edit it"},
		{Role: "assistant", Thinking: "finding editor", ToolCalls: []api.ToolCall{
			{ID: "note", Function: api.ToolCallFunction{Name: "synthetic_note"}},
			{ID: "find", Function: api.ToolCallFunction{Name: "tool_search"}},
		}},
		{Role: "tool", ToolCallID: "find", ToolName: "tool_search", Content: definitions},
		{Role: "tool", ToolCallID: "note", ToolName: "synthetic_note", Content: "keep this note"},
	}
	for _, tc := range []struct {
		name     string
		renderer Renderer
		marker   string
	}{
		{"glm", &glm53Renderer{}, "<tool_response><tools>\n"},
		{"glm-flash", &glm53Renderer{vision: true}, "<tool_response><tools>\n"},
		{"deepseek", &DeepSeekV41Renderer{}, "<｜System｜>\n\n## Tools"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			render := func(messages []api.Message, tools []api.Tool) string {
				t.Helper()
				out, err := tc.renderer.Render(messages, tools, nil)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			before := render(messages[:1], tools)
			prompt := render(messages, tools)
			if !strings.HasPrefix(prompt, before) {
				t.Fatal("discovery changed the prompt prefix")
			}
			tail := prompt[len(before):]
			if !strings.Contains(tail, "synthetic_note") || !strings.Contains(tail, "keep this note") ||
				strings.Count(prompt, "workspace.edit") != 1 || !strings.Contains(tail, tc.marker) ||
				strings.Index(tail, tc.marker) < strings.Index(tail, "keep this note") {
				t.Fatalf("want synthetic call and result followed by one native declaration, got %s", tail)
			}

			followup := append(messages, api.Message{Role: "user", Content: "continue now"})
			next := render(followup, tools)
			if pos := strings.Index(next, "workspace.edit"); pos < 0 || pos > strings.Index(next, "continue now") {
				t.Fatalf("discovery moved past the next user message: %s", next)
			}

			// The first declaration can arrive after a synthetic search.
			if got := render(followup, nil); !strings.Contains(got, "finding editor") || !strings.Contains(got, tc.marker) {
				t.Fatalf("lost history with only late declarations: %s", got)
			}

			// The whole output must survive if just one member is unsupported.
			mixed := append([]api.Message(nil), messages...)
			mixed[2].Content = strings.TrimSuffix(definitions, "]") + `,{"type":"other","data":"keep me"}]`
			if got := render(mixed, tools); !strings.Contains(got, mixed[2].Content) {
				t.Fatalf("lost mixed result: %s", got)
			}

			// Even schema-shaped JSON is just data when a synthetic tool returns it.
			synthetic := []api.Message{messages[0], {Role: "assistant", ToolCalls: messages[1].ToolCalls[:1]}, messages[3]}
			synthetic[1].Thinking = "same turn"
			synthetic[2].Content = definitions
			for _, initial := range [][]api.Tool{nil, tools} {
				got := render(synthetic, initial)
				if !strings.Contains(got, "synthetic_note") || !strings.Contains(got, definitions) || !strings.Contains(got, "same turn") {
					t.Fatalf("synthetic replay changed: %s", got)
				}
			}
		})
	}
}

func TestAnthropicToolSearchReplay(t *testing.T) {
	const body = `{
		"tools":[
			{"name":"ToolSearch","input_schema":{"type":"object"}},
			{"name":"Monitor","description":"watch a build","defer_loading":true,"input_schema":{"type":"object","properties":{"duration":{"type":"integer"}}}}
		],
		"messages":[
			{"role":"user","content":"watch this"},
			{"role":"assistant","content":[{"type":"tool_use","id":"s","name":"ToolSearch","input":{"query":"Monitor"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"s","content":[{"type":"text","text":"Found a tool."},{"type":"tool_reference","tool_name":"Monitor"}]}]},
			{"role":"assistant","content":[{"type":"tool_use","id":"m","name":"Monitor","input":{"duration":4}},{"type":"tool_use","id":"n","name":"synthetic_note","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"m","content":"done"},{"type":"tool_result","tool_use_id":"n","content":"kept note"}]}
		]
	}`
	var req anthropic.MessagesRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	convert := func(req anthropic.MessagesRequest) *api.ChatRequest {
		t.Helper()
		chat, err := anthropic.FromMessagesRequest(req)
		if err != nil {
			t.Fatal(err)
		}

		return chat
	}
	chat := convert(req)
	req.Messages = req.Messages[:1]
	start := convert(req)
	if len(chat.Tools) != 1 || chat.Tools[0].Function.Name != "ToolSearch" {
		t.Fatalf("initial tools: %v", chat.Tools)
	}
	for _, tc := range []struct {
		name     string
		renderer Renderer
		marker   string
	}{
		{"glm", &glm53Renderer{}, "Found a tool.</tool_response><tool_response><tools>"},
		{"glm-flash", &glm53Renderer{vision: true}, "Found a tool.</tool_response><tool_response><tools>"},
		{"deepseek", &DeepSeekV41Renderer{}, "<｜System｜>\n\n## Tools"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before, err := tc.renderer.Render(start.Messages, start.Tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			after, err := tc.renderer.Render(chat.Messages, chat.Tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(after, before) || strings.Count(after, "watch a build") != 1 {
				t.Fatalf("want stable prefix and exactly one declaration: %s", after)
			}
			tail := after[len(before):]
			for _, want := range []string{"Found a tool.", tc.marker, "synthetic_note", "kept note"} {
				if !strings.Contains(tail, want) {
					t.Errorf("missing %q in %s", want, tail)
				}
			}

		})
	}

	p := parsers.ParserForName("glm-5.3")
	if tools := toolsearch.InitParser(p, chat.Tools, chat.Messages, nil); len(tools) != 1 {
		t.Fatalf("parser changed initial declarations: %v", tools)
	}
	_, _, calls, err := p.Add(`</think><tool_call>Monitor<arg_key>duration</arg_key><arg_value>4</arg_value></tool_call>`, true)
	if err != nil || len(calls) != 1 || calls[0].Function.Arguments.String() != `{"duration":4}` {
		t.Fatalf("lost discovered argument type: calls=%v err=%v", calls, err)
	}
}
