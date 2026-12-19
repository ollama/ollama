package renderers

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/model/parsers"
)

func TestGLM4PublisherTemplates(t *testing.T) {
	// Source revisions on huggingface.co/zai-org:
	// GLM-4.6 at be72194883d968d7923a07e2f61681ea9a2826d1.
	// GLM-4.7 at 602d01efcdd332c5238ca4bcede555defbe83eb7.
	// GLM-4.7-Flash at 7dd20894a642a0aa287e9827cb1a1f7f91386b67 has the
	// same template as GLM-4.7 and uses a different tokenizer.
	const fullTokenizer = "9340665016419c825c4bdabbcc9acc43b7ca2c68ce142724afa829abb1be5efd"
	const flashTokenizer = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
	for _, model := range []struct {
		name, template, digest string
		legacy                 bool
	}{
		{"glm-4.6", "glm46_chat_template.jinja", "44f815868bf02fa458dd2f741a338046f4bf45f398eb6d067766726b9d96cce3", true},
		{"glm-4.7", "glm47_chat_template.jinja", "d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375", false},
	} {
		t.Run(model.name, func(t *testing.T) {
			path, err := filepath.Abs(filepath.Join("testdata", model.template))
			if err != nil {
				t.Fatal(err)
			}
			readGLMFixture(t, path, model.digest)
			cases := glm4PublisherCases(t, model.legacy)
			goldenPath := filepath.Join("testdata", model.name+"-publisher-prompts.json")
			var live []glmJinjaOutput
			if os.Getenv("VERIFY_JINJA2") != "" {
				inputs := make([]glmJinjaInput, 0, len(cases))
				for _, tc := range cases {
					inputs = append(inputs, tc.reference)
				}
				full := os.Getenv("GLM4_TOKENIZER_JSON")
				live = runGLMPublisherTemplate(t, path, full, inputs)
				if full != "" {
					checkGLM4Tokenizer(t, cases, live, full, fullTokenizer)
				}
				if flash := os.Getenv("GLM47_FLASH_TOKENIZER_JSON"); !model.legacy && flash != "" {
					checkGLM4Tokenizer(t, cases, runGLMPublisherTemplate(t, path, flash, inputs), flash, flashTokenizer)
				}
			}
			data, err := os.ReadFile(goldenPath)
			if err != nil {
				t.Fatal(err)
			}
			var golden map[string]string
			if err := json.Unmarshal(data, &golden); err != nil {
				t.Fatal(err)
			}
			if len(golden) != len(cases) {
				t.Fatalf("%d saved prompts for %d cases", len(golden), len(cases))
			}
			for i, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					want, exists := golden[tc.name]
					if !exists {
						t.Fatalf("no publisher prompt for %q", tc.name)
					}
					if live != nil && (live[i].Error != "" || live[i].Prompt != want) {
						t.Fatalf("saved prompt differs from publisher\ngot  %q\nwant %q\nerror %s", live[i].Prompt, want, live[i].Error)
					}
					if tc.render == nil {
						return
					}
					got, err := tc.render()
					if err != nil || got != want {
						t.Fatalf("native prompt differs from publisher\ngot  %q\nwant %q\nerror %v", got, want, err)
					}
				})
			}
		})
	}
}

func readGLMFixture(t *testing.T, path, digest string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != digest {
		t.Fatalf("%s digest = %s, want %s", filepath.Base(path), got, digest)
	}
	return data
}

func checkGLM4Tokenizer(t *testing.T, cases []glm4PublisherCase, reference []glmJinjaOutput, path, digest string) {
	t.Helper()
	tok, err := tokenizer.LoadFromBytes(readGLMFixture(t, path, digest))
	if err != nil {
		t.Fatal(err)
	}
	for i, tc := range cases {
		if tc.render == nil || reference[i].Error != "" {
			continue
		}
		got, err := tc.render()
		if err != nil || !slices.Equal(tok.Encode(got, false), reference[i].IDs) {
			t.Errorf("%s on %s differs from publisher token IDs: %v", tc.name, filepath.Base(path), err)
		}
	}
}

type glm4PublisherCase struct {
	name      string
	reference glmJinjaInput
	render    func() (string, error)
}

func glm4PublisherCases(t *testing.T, legacy bool) []glm4PublisherCase {
	t.Helper()
	off, on := false, true
	render := (&GLM46Renderer{}).Render
	if !legacy {
		render = func(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
			return RenderWithRenderer("glm-4.7", messages, tools, think)
		}
	}
	const definitions = `[{"type":"function","function":{"name":"lookup","description":"見る <a>& text\nline","parameters":{"type":"object","required":["z"],"properties":{"z":{"type":"string"},"a":{"type":"integer"},"data":{"type":"object"},"label":{"type":"string"}}}}},{"type":"function","function":{"name":"next","parameters":{"type":"object"}}}]`
	var declarations api.Tools
	if err := json.Unmarshal([]byte(definitions), &declarations); err != nil {
		t.Fatal(err)
	}
	// Match the public Ollama schema for the tool list. Message JSON below is
	// passed unmodified to Jinja to catch any loss during native decoding.
	tools, err := json.Marshal(declarations)
	if err != nil {
		t.Fatal(err)
	}
	const calls = `{"role":"assistant","reasoning_content":" Plan. \n","content":" \u001cchecking \u0085","tool_calls":[{"id":"z","function":{"name":"lookup","arguments":{"z":"  東京 & <a>\n","empty":"","a":17,"data":{"a":[1,null,true,"<&>"],"z":false},"nil":null}}},{"id":"a","function":{"name":"next","arguments":{}}}]}`
	const results = `{"role":"tool","tool_call_id":"a","content":"\n <already> & 東京 \n"},{"role":"tool","tool_call_id":"z","content":""}`
	var cases []glm4PublisherCase
	add := func(name, raw string, toolJSON json.RawMessage, thinking *bool) {
		var messages []api.Message
		if err := json.Unmarshal([]byte(raw), &messages); err != nil {
			t.Fatal(err)
		}
		var rawMessages []struct {
			Reasoning string `json:"reasoning_content"`
		}
		if err := json.Unmarshal([]byte(raw), &rawMessages); err != nil {
			t.Fatal(err)
		}
		for i := range messages {
			messages[i].Thinking = rawMessages[i].Reasoning
		}
		var nativeTools api.Tools
		if toolJSON != nil {
			if err := json.Unmarshal(toolJSON, &nativeTools); err != nil {
				t.Fatal(err)
			}
		}
		var think *api.ThinkValue
		if thinking != nil {
			think = &api.ThinkValue{Value: *thinking}
		}
		reference := glmJinjaInput{Messages: json.RawMessage(raw), Tools: toolJSON, EnableThinking: thinking, GenerationPrompt: true}
		if !legacy {
			reference.ClearThinking = &off
		}
		cases = append(cases, glm4PublisherCase{name, reference, func() (string, error) {
			return render(messages, nativeTools, think)
		}})
	}
	add("empty history", `[]`, nil, nil)
	add("empty history with thinking disabled", `[]`, nil, &off)
	add("empty tools and default thinking", `[{"role":"user","content":" hello \n"}]`, json.RawMessage(`[]`), nil)
	add("tools with no history", `[]`, tools, &on)
	add("system and user whitespace", `[{"role":"system","content":" first\n"},{"role":"user","content":"東京"},{"role":"system","content":"last\n"}]`, nil, &on)
	add("unknown role is ignored", `[{"role":"custom","content":"ignored"},{"role":"user","content":"next"}]`, nil, nil)
	add("thinking disabled and prior no-think suffix", `[{"role":"user","content":"first/nothink"},{"role":"assistant","content":"done"},{"role":"user","content":"again"}]`, nil, &off)
	add("explicit reasoning before last user", `[`+calls+`,{"role":"user","content":"next"}]`, nil, &on)
	add("assistant before any user retains reasoning", `[`+calls+`]`, nil, &on)
	add("legacy reasoning tag and trimmed answer", `[{"role":"user","content":"go"},{"role":"assistant","content":"\n<think> \n plan \n</think>\n answer \u001c"}]`, nil, nil)
	add("last closing tag and nearest opener", `[{"role":"assistant","content":"prefix<think>skip<think>keep</think>extra</think>final"}]`, nil, nil)
	add("legacy closing tag without opening tag", `[{"role":"assistant","content":"reason</think>answer"}]`, nil, nil)
	add("explicit reasoning leaves tags in visible text", `[{"role":"assistant","reasoning_content":"explicit","content":" <think>literal</think> answer "}]`, nil, nil)
	add("empty and whitespace-only assistant", `[{"role":"assistant","content":" \n\t"},{"role":"assistant","reasoning_content":" \t","content":""}]`, nil, nil)
	add("ordered declarations calls and typed arguments", `[{"role":"user","content":"lookup"},`+calls+`]`, tools, &on)
	add("parallel results preserve arrival order", `[{"role":"user","content":"lookup"},`+calls+`,`+results+`,{"role":"user","content":"next"}]`, tools, &off)
	add("leading tool and separate result groups", `[{"role":"tool","content":"unpaired"},`+calls+`,`+results+`,{"role":"assistant","content":"done"},{"role":"tool","content":"separate"}]`, nil, nil)
	add("repeated unknown and missing result IDs", `[`+calls+`,{"role":"tool","tool_call_id":"other","content":"1"},{"role":"tool","tool_call_id":"a","content":"2"},{"role":"tool","tool_call_id":"a","content":"3"},{"role":"tool","content":"4"}]`, nil, nil)
	const exactObject = `{"z":9007199254740993,"a":1.0,"nested":[{"b":null,"a":false}]}`
	add("native nested tool arguments keep order and precision", `[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":{"data":`+exactObject+`}}}]}]`, nil, nil)

	add("streamed tool calls replayed with results", `[{"role":"user","content":"Check this."},{"role":"assistant","reasoning_content":"plan","content":"Checking.","tool_calls":[{"function":{"name":"lookup","arguments":{"z":"null","a":17,"data":{"a":[1,null,true],"z":false},"label":"\n 東京 <x> & coast \n"}}},{"function":{"name":"next","arguments":{}}}]},`+results+`]`, tools, &on)
	cases[len(cases)-1].render = func() (string, error) {
		parser := parsers.ParserForName("glm-4.7")
		start := ""
		if legacy {
			parser = &parsers.GLM46Parser{}
			start = "<think>"
		}
		think := &api.ThinkValue{Value: true}
		parser.Init(declarations, nil, think)
		var content, reasoning strings.Builder
		var calls []api.ToolCall
		chunks := []string{start + "plan</thi", "nk>Checking.<tool_ca", `ll>lookup<arg_key>z</arg_key><arg_value>null</arg_value><arg_key>a</arg_key><arg_value>17</arg_value><arg_key>data</arg_key><arg_value>{"a":[1,null,true],"z":false}</arg_value>`, "<arg_key>label</arg_key><arg_value>\n 東京 <x> & coast \n</arg_value></tool_call>", "<tool_call>next</tool_call>"}
		for i, chunk := range chunks {
			text, thinking, parsed, err := parser.Add(chunk, i == len(chunks)-1)
			if err != nil {
				return "", err
			}
			content.WriteString(text)
			reasoning.WriteString(thinking)
			calls = append(calls, parsed...)
		}
		if len(calls) != 2 {
			return "", fmt.Errorf("parsed %d tool calls, want 2", len(calls))
		}
		if got, _ := calls[0].Function.Arguments.Get("z"); got != "null" {
			return "", fmt.Errorf("string argument z = %v (%T), want literal null string", got, got)
		}
		messages := []api.Message{
			{Role: "user", Content: "Check this."},
			{Role: "assistant", Content: content.String(), Thinking: reasoning.String(), ToolCalls: calls},
			{Role: "tool", Content: "\n <already> & 東京 \n"},
			{Role: "tool"},
		}
		return render(messages, declarations, think)
	}

	// These cases exercise controls and message shapes that Ollama's native
	// chat schema cannot represent. The goldens still come from live Jinja.
	publisher := func(name, messages string, generation bool, clear *bool) {
		cases = append(cases, glm4PublisherCase{name: name, reference: glmJinjaInput{
			Messages: json.RawMessage(messages), GenerationPrompt: generation, ClearThinking: clear,
		}})
	}
	publisher("publisher-only assistant ending without generation prompt", `[`+calls+`]`, false, nil)
	publisher("publisher-only explicit empty reasoning", `[{"role":"assistant","reasoning_content":"","content":"<think>literal</think>answer"}]`, true, nil)
	publisher("publisher-only nonstring reasoning falls back to tags", `[{"role":"assistant","reasoning_content":42,"content":"<think>legacy</think>answer"}]`, true, nil)
	publisher("publisher-only structured visible text", `[{"role":"user","content":[{"type":"text","text":" keep "},"literal ",{"type":"image"},42]},{"role":"system","content":{"a":1}},{"role":"assistant","content":42},{"role":"user","content":[]}]`, true, nil)
	publisher("publisher-only direct flat tool call", `[{"role":"assistant","tool_calls":[{"name":"lookup","arguments":{"data":{"z":9007199254740993,"a":1.0}}}]}]`, true, nil)
	publisher("publisher-only grouped results and raw fallbacks", `[`+calls+`,{"role":"tool","content":[{"output":"first"},"second",{"other":3},{"output":null},false]},{"role":"tool","content":[]}]`, true, nil)
	if !legacy {
		publisher("publisher-only omitted clear-thinking strips history", `[`+calls+`,{"role":"user","content":"next"}]`, true, nil)
		publisher("publisher-only explicit clear-thinking keeps current turn", `[`+calls+`,{"role":"user","content":"next"},`+calls+`]`, true, &on)
	}
	return cases
}
