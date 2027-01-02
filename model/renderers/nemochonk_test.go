package renderers

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/tokenizer"
)

func nemoChonkCall(name string, kv ...any) api.ToolCall {
	args := api.NewToolCallFunctionArguments()
	for i := 0; i < len(kv); i += 2 {
		args.Set(kv[i].(string), kv[i+1])
	}
	return api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: args}}
}

type nemoChonkV15Case struct {
	Name     string        `json:"name"`
	Messages []api.Message `json:"messages"`
	Tools    []api.Tool    `json:"tools,omitempty"`
	Think    any           `json:"think"`
	Prompt   string        `json:"prompt"`
	IDs      []int32       `json:"ids"`
}

// TestNemoChonkV15Prompts compares the renderer with mistral_common
// 2.0.0rc1's v15 encodings of the same conversations, saved in testdata.
// Ollama always writes a tool's "required" before its "properties", so the
// saved tools do too. VERIFY_MISTRAL_COMMON=1 re-encodes the cases with the
// python3 on PATH, and NEMOCHONK_TEKKEN_JSON (the checkpoint's tekken.json)
// also compares token IDs.
func TestNemoChonkV15Prompts(t *testing.T) {
	data, err := os.ReadFile("testdata/nemochonk_v15_prompts.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []nemoChonkV15Case
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	tekken := os.Getenv("NEMOCHONK_TEKKEN_JSON")
	if os.Getenv("VERIFY_MISTRAL_COMMON") != "" {
		if tekken == "" {
			t.Fatal("VERIFY_MISTRAL_COMMON needs NEMOCHONK_TEKKEN_JSON")
		}
		verifyNemoChonkV15Cases(t, data, cases, tekken)
	}
	var tok *tokenizer.Tokenizer
	if tekken != "" {
		data, err := os.ReadFile(tekken)
		if err != nil {
			t.Fatal(err)
		}
		if tok, err = tokenizer.LoadTekken(data); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			var think *api.ThinkValue
			if c.Think != nil {
				think = &api.ThinkValue{Value: c.Think}
			}
			got, err := (&NemoChonkRenderer{}).Render(c.Messages, c.Tools, think)
			if err != nil {
				t.Fatal(err)
			}
			if got != c.Prompt {
				t.Fatalf("Render =\n%q\nwant\n%q", got, c.Prompt)
			}
			segments, err := (&NemoChonkRenderer{}).RenderSegments(c.Messages, c.Tools, think)
			if err != nil {
				t.Fatal(err)
			}
			if joined := JoinSegments(segments); joined != got {
				t.Fatalf("segments join to\n%q\nwant\n%q", joined, got)
			}
			if tok == nil {
				return
			}
			// Content is encoded as text, as in mistral_common.
			encoded := make([]tokenizer.Segment, len(segments))
			for i, s := range segments {
				encoded[i] = tokenizer.Segment{Text: s.Text, Literal: s.Content}
			}
			if ids := tok.EncodeSegments(encoded, false); !slices.Equal(ids, c.IDs) {
				t.Fatalf("token IDs differ\ngot  %v\nwant %v", ids, c.IDs)
			}
			// Only the literal cases differ when encoded whole.
			whole := slices.Equal(tok.Encode(got, false), c.IDs)
			if literal := strings.HasPrefix(c.Name, "literal_control"); whole == literal {
				t.Fatalf("encoding the whole prompt matches the reference: %v, want %v", whole, !literal)
			}
		})
	}
}

// Message text, tool definitions, calls and results are content; only the
// format's markup is not.
func TestNemoChonkRenderSegments(t *testing.T) {
	call := nemoChonkCall("get_weather", "city", "[INST]")
	call.ID = "a"
	messages := []api.Message{
		{Role: "system", Content: "No [TOOL_CALLS]."},
		{Role: "user", Content: "Hi </s>"},
		{Role: "assistant", Thinking: "at [/THINK]", Content: "say [INST]", ToolCalls: []api.ToolCall{call}},
		{Role: "tool", Content: "[/TOOL_RESULTS]", ToolCallID: "a"},
		{Role: "assistant", Content: "ok [THINK] "},
	}
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "get_weather"}}}
	got, err := (&NemoChonkRenderer{}).RenderSegments(messages, tools, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []Segment{
		{Text: "<s>[SYSTEM_PROMPT]"},
		{Text: "No [TOOL_CALLS].", Content: true},
		{Text: "[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"},
		{Text: `[{"type": "function", "function": {"name": "get_weather", "description": "", "parameters": {}}}]`, Content: true},
		{Text: `[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]`},
		{Text: "Hi </s>", Content: true},
		{Text: "[/INST][THINK]"},
		{Text: "at [/THINK]", Content: true},
		{Text: "[/THINK]"},
		{Text: "say [INST]", Content: true},
		{Text: "[TOOL_CALLS]"},
		{Text: "get_weather", Content: true},
		{Text: "[ARGS]"},
		{Text: `{"city": "[INST]"}`, Content: true},
		{Text: "</s>[TOOL_RESULTS]"},
		{Text: "[/TOOL_RESULTS]", Content: true},
		{Text: "[/TOOL_RESULTS]"},
		{Text: "ok [THINK]", Content: true},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("segments:\n%+v\nwant\n%+v", got, want)
	}
}

// verifyNemoChonkV15Cases re-encodes the saved cases with mistral_common. It
// reads the saved bytes, since a round trip through Go would lose argument
// spellings such as 48.0 and 19-digit integers.
func verifyNemoChonkV15Cases(t *testing.T, data []byte, cases []nemoChonkV15Case, tekken string) {
	t.Helper()
	cmd := exec.Command("python3", "-I", "-c", nemoChonkV15Script, tekken)
	cmd.Stdin = bytes.NewReader(data)
	cmd.Stderr = os.Stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("mistral_common: %v", err)
	}
	var encoded []struct {
		Prompt string  `json:"prompt"`
		IDs    []int32 `json:"ids"`
	}
	if err := json.Unmarshal(out, &encoded); err != nil {
		t.Fatal(err)
	}
	for i, c := range cases {
		if encoded[i].Prompt != c.Prompt || !slices.Equal(encoded[i].IDs, c.IDs) {
			t.Errorf("%s: saved encoding differs from mistral_common:\n%q", c.Name, encoded[i].Prompt)
		}
	}
}

// nemoChonkV15Script maps Ollama's chat messages to mistral_common's and
// prints each case's encoding, special tokens spelled out.
const nemoChonkV15Script = `
import json, sys
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tok = MistralTokenizer.from_file(sys.argv[1])
inner = tok.instruct_tokenizer.tokenizer
out = []
for case in json.load(sys.stdin):
    messages = []
    for m in case["messages"]:
        if m["role"] == "tool":
            messages.append({"role": "tool", "tool_call_id": m["tool_call_id"], "name": m["tool_name"], "content": m["content"]})
        elif m["role"] == "assistant":
            content = [{"type": "thinking", "thinking": m["thinking"]}] if m.get("thinking") else []
            content += [{"type": "text", "text": m["content"]}] if m.get("content") else []
            calls = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}} for c in m.get("tool_calls", [])]
            messages.append({"role": "assistant", "content": content or None, "tool_calls": calls or None})
        else:
            messages.append({"role": m["role"], "content": m.get("content", "")})
    if messages[-1]["role"] == "assistant" and not messages[-1]["tool_calls"]:
        messages[-1]["prefix"] = True
    request = {"messages": messages, "reasoning_effort": case["think"]}
    if case.get("tools"):
        request["tools"] = case["tools"]
    ids = tok.encode_chat_completion(ChatCompletionRequest(**request)).tokens
    prompt = inner.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
    out.append({"prompt": prompt, "ids": ids})
json.dump(out, sys.stdout, ensure_ascii=False)
`

// Ollama clients may send tool results without IDs; those keep their order.
func TestNemoChonkRendererResultsWithoutIDs(t *testing.T) {
	messages := []api.Message{
		{Role: "user", Content: "Paris and Rome?"},
		{Role: "assistant", ToolCalls: []api.ToolCall{nemoChonkCall("get_weather", "city", "Paris"), nemoChonkCall("get_weather", "city", "Rome")}},
		{Role: "tool", Content: "Sun"},
		{Role: "tool", Content: "Rain"},
	}
	got, err := (&NemoChonkRenderer{}).Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := "[TOOL_RESULTS]Sun[/TOOL_RESULTS][TOOL_RESULTS]Rain[/TOOL_RESULTS]"; !strings.HasSuffix(got, want) {
		t.Errorf("Render = %q, want suffix %q", got, want)
	}
}

func TestNemoChonkRendererMultipartToolResults(t *testing.T) {
	// OpenAI splits each result into messages. The images retain their
	// input indices even when the renderer restores the call order.
	var req openai.ChatCompletionRequest
	if err := json.Unmarshal([]byte(`{
		"model":"mistral-5-nano",
		"messages":[
			{"role":"user","content":"Compare"},
			{"role":"assistant","tool_calls":[
				{"id":"a","type":"function","function":{"name":"screenshot","arguments":"{}"}},
				{"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}
			]},
			{"role":"tool","tool_call_id":"b","content":[
				{"type":"text","text":"B"},
				{"type":"image_url","image_url":{"url":"data:image/png;base64,Yg=="}}
			]},
			{"role":"tool","tool_call_id":"a","content":[
				{"type":"text","text":"A"},
				{"type":"text","text":" before "},
				{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},
				{"type":"text","text":" after"}
			]}
		]
	}`), &req); err != nil {
		t.Fatal(err)
	}
	chat, err := openai.FromChatRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	got, err := (&NemoChonkRenderer{}).Render(chat.Messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := "[TOOL_RESULTS]A before [img-1] after[/TOOL_RESULTS][TOOL_RESULTS][img-0]B[/TOOL_RESULTS]"
	if !strings.HasSuffix(got, want) {
		t.Errorf("Render = %q, want suffix %q", got, want)
	}
}

func TestNemoChonkRendererImageOrder(t *testing.T) {
	text := api.Message{Role: "user", Content: "Describe"}
	image := api.Message{Role: "user", Images: []api.ImageData{{1}}}
	for _, tc := range []struct {
		name  string
		parts []api.Message
		want  string
	}{
		{"trailing image", []api.Message{text, image}, "[img-0]Describe"},
		{"leading image", []api.Message{image, text}, "[img-0]Describe"},
		{"interleaved", []api.Message{text, image, text}, "Describe[img-0]Describe"},
		{"two images", []api.Message{text, image, image}, "Describe[img-0][img-1]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := (&NemoChonkRenderer{}).Render(tc.parts, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if want := "[INST]" + tc.want + "[/INST]"; !strings.HasSuffix(got, want) {
				t.Errorf("Render = %q, want suffix %q", got, want)
			}
		})
	}
}

func TestNemoChonkRendererEffort(t *testing.T) {
	r := &NemoChonkRenderer{}
	if !r.Thinking().Valid() {
		t.Fatal("thinking descriptor is invalid")
	}
	for _, bad := range []any{false, "medium", "xhigh"} {
		if _, err := r.Render([]api.Message{{Role: "user", Content: "Hi"}}, nil, &api.ThinkValue{Value: bad}); err == nil {
			t.Errorf("effort %v rendered", bad)
		}
	}
}

func TestNemoChonkRendererImages(t *testing.T) {
	image := func(n int) []api.ImageData { return make([]api.ImageData, n) }
	call := nemoChonkCall("screenshot")
	call.ID = "a"
	messages := []api.Message{
		{Role: "user", Content: "Compare [img-0]", Images: image(2)},
		{Role: "user", Content: "these"},
		{Role: "user", Content: "[img] then [img-9]", Images: image(1)},
		{Role: "assistant", ToolCalls: []api.ToolCall{call}},
		{Role: "tool", Images: image(1), ToolCallID: "a"},
	}
	got, err := (&NemoChonkRenderer{}).RenderSegments(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []Segment{
		{Text: `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][img-1]`},
		{Text: "Compare ", Content: true},
		{Text: "[img-0]"},
		{Text: "these", Content: true},
		{Text: "[img-2]"},
		{Text: " then [img-9]", Content: true},
		{Text: "[/INST][TOOL_CALLS]"},
		{Text: "screenshot", Content: true},
		{Text: "[ARGS]"},
		{Text: "{}", Content: true},
		{Text: "</s>[TOOL_RESULTS][img-3][/TOOL_RESULTS]"},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("segments:\n%+v\nwant\n%+v", got, want)
	}
	for _, role := range []string{"system", "assistant"} {
		if _, err := (&NemoChonkRenderer{}).Render([]api.Message{{Role: role, Images: image(1)}}, nil, nil); err == nil {
			t.Errorf("%s image rendered", role)
		}
	}
}

func TestNemoChonkRendererResolvedEffort(t *testing.T) {
	r := &NemoChonkRenderer{}
	for _, c := range []struct {
		think *api.ThinkValue
		want  string
	}{
		{nil, "high"},
		{&api.ThinkValue{Value: false}, "low"},
		{&api.ThinkValue{Value: true}, "high"},
		{&api.ThinkValue{Value: "low"}, "low"},
		{&api.ThinkValue{Value: "max"}, "max"},
		{&api.ThinkValue{Value: "medium"}, "high"},
	} {
		got, err := r.Render([]api.Message{{Role: "user", Content: "Hi"}}, nil, ResolveThinking(c.think, r.Thinking()))
		if err != nil {
			t.Fatalf("think %v: %v", c.think, err)
		}
		if want := `[MODEL_SETTINGS]{"reasoning_effort": "` + c.want + `"}[/MODEL_SETTINGS]`; !strings.Contains(got, want) {
			t.Errorf("think %v rendered %q, want %s", c.think, got, want)
		}
	}
}
