package renderers

import (
	"encoding/json"
	"testing"
)

// These shapes exercise publisher inputs outside the native Chat schema,
// including deferred tool declarations and structured tool references.
func testGLM53PublisherOnly(t *testing.T, path string, flash bool) {
	t.Helper()
	const prefix = "[gMASK]<sop><|system|>Reasoning Effort: Max"
	const generation = "<|assistant|><think>"
	const assistant = "<|assistant|><think></think>"
	const observation = "<|observation|>"
	const calls = `{"role":"assistant","tool_calls":[{"tool_call_id":"z","id":"wrong","name":"zero","arguments":{}},{"id":"a","name":"one","arguments":{}}]}`
	const callText = assistant + "<tool_call>zero</tool_call><tool_call>one</tool_call>"
	const rawTools = `[
	  {"name":"live","strict":false,"description":"常時"},
	  {"function":{"name":"on_demand","defer_loading":true,"parameters":{"type":"object"}}},
	  {"function":{"name":"hidden_string","defer_loading":"false"}},
	  {"function":{"name":"hidden_array","defer_loading":[false]}},
	  {"function":{"name":"null","defer_loading":null}},
	  {"function":{"name":"zero","defer_loading":0}},
	  {"function":{"name":"empty_string","defer_loading":""}},
	  {"function":{"name":"empty_array","defer_loading":[]}},
	  {"function":{"name":"empty_object","defer_loading":{}}}
	]`
	const loaded = "<tool_response><tools>\n" + `{"name": "on_demand", "parameters": {"type": "object"}}` + "\n</tools></tool_response>"
	const live = "<tool_response><tools>\n" + `{"name": "live", "description": "常時"}` + "\n</tools></tool_response>"
	const emptyReferences = "<tool_response><tools>\n</tools></tool_response>"
	const reminders = "<reminder>You are unable to process this "
	image := reminders + "image because you don't have multi-modal input ability. Try different methods.</reminder>"
	video := reminders + "video because you don't have multi-modal input ability. Try different methods.</reminder>"
	audio := reminders + "audio because you don't have multi-modal input ability. Try different methods.</reminder>"
	if flash {
		image = "<|begin_of_image|><|image|><|end_of_image|>"
		video = "<|begin_of_video|><|video|><|end_of_video|>"
		audio = "<|begin_of_audio|><|end_of_audio|>"
	}

	cases := []struct {
		label, messages, tools, want string
		clear, noGeneration          bool
	}{
		{
			label: "no continuation for an assistant-ending publisher call", noGeneration: true,
			messages: "[" + calls + "]", want: callText,
		},
		{
			label: "clear thinking strips only turns before the last user", clear: true,
			messages: `[{"role":"assistant","reasoning_content":"discard","content":"old"},{"role":"user","content":"next"},{"role":"assistant","content":"<think>retain</think>new"}]`,
			want:     assistant + "old<|user|>next<|assistant|><think>retain</think>new",
		},
		{
			label: "clear thinking can retain reasoning with no user yet", clear: true,
			messages: `[{"role":"assistant","reasoning_content":"keep","content":"answer"}]`,
			want:     "<|assistant|><think>keep</think>answer",
		},
		{
			label:    "explicit empty publisher reasoning owns the field",
			messages: `[{"role":"assistant","reasoning_content":"","content":"<think>literal</think>answer"}]`,
			want:     assistant + "<think>literal</think>answer",
		},
		{
			label:    "nonstrings fall back to legacy thinking",
			messages: `[{"role":"assistant","reasoning_content":42,"content":"<think>hidden</think>answer"}]`,
			want:     "<|assistant|><think>hidden</think>answer",
		},
		{
			label:    "mixed structured content with all media aliases and an ignored part",
			messages: `[{"role":"user","content":[{"type":"text","text":"start "},"literal ",{"type":"image"},{"type":"image_url"},{"type":"video"},{"type":"video_url"},{"type":"audio"},{"type":"audio_url"},{"type":"input_audio"},{"type":"other","text":"drop"},42," end"]}]`,
			want:     "<|user|>start literal " + image + image + video + video + audio + audio + audio + " end",
		},
		{
			label:    "null and empty iterable, then mapping and scalar fallback",
			messages: `[{"role":"user","content":null},{"role":"user","content":[]},{"role":"system","content":{"field":7}},{"role":"assistant","content":42}]`,
			want:     "<|user|><|user|><|system|>{'field': 7}" + assistant + "42",
		},
		{
			label:    "tool_call_id wins and flat calls are sorted against result id fallback",
			messages: "[" + calls + `,{"role":"tool","id":"a","content":"first-arrival"},{"role":"tool","tool_call_id":"z","id":"a","content":"second-arrival"}]`,
			want:     callText + observation + "<tool_response>second-arrival</tool_response><tool_response>first-arrival</tool_response>",
		},
		{
			label:    "raw nested arguments keep order and number spelling",
			messages: `[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":{"obj":{"z":9007199254740993,"a":1.0},"flag":false}}}]}]`,
			want:     assistant + `<tool_call>lookup<arg_key>obj</arg_key><arg_value>{"z": 9007199254740993, "a": 1.0}</arg_value><arg_key>flag</arg_key><arg_value>false</arg_value></tool_call>`,
		},
		{
			label:    "direct references follow their own order and omit unknown tools",
			messages: `[{"role":"tool","content":[{"type":"tool_reference","name":"missing"},{"type":"tool_reference","name":"on_demand"},{"type":"tool_reference","name":"live"},{"type":"tool_reference","name":"on_demand"}]},{"role":"tool","content":[{"type":"tool_reference","name":"missing"}]}]`,
			tools:    rawTools,
			want: observation + "<tool_response><tools>\n" +
				`{"name": "on_demand", "parameters": {"type": "object"}}` + "\n" +
				`{"name": "live", "description": "常時"}` + "\n" +
				`{"name": "on_demand", "parameters": {"type": "object"}}` + "\n</tools></tool_response>" + emptyReferences,
		},
		{
			label:    "a leading text block selects ordinary tool output",
			messages: `[{"role":"tool","content":[{"type":"text","text":"Found it."},{"type":"tool_reference","name":"on_demand"}]}]`,
			tools:    rawTools,
			want:     observation + "<tool_response>Found it.</tool_response>",
		},
		{
			label:    "sorted nested outputs and direct message are merged by id",
			messages: "[" + calls + `,{"role":"tool","content":[{"id":"a","output":[{"type":"tool_reference","name":"on_demand"}]}]},{"role":"tool","id":"z","content":"zero"}]`,
			tools:    rawTools, want: callText + observation + "<tool_response>zero</tool_response>" + loaded,
		},
		{
			label:    "sort mixed structured outputs within one message",
			messages: "[" + calls + `,{"role":"tool","content":[{"id":"a","output":[{"type":"text","text":"one"}]},{"tool_call_id":"z","output":[{"type":"tool_reference","name":"live"}]}]}]`,
			tools:    rawTools, want: callText + observation + live + "<tool_response>one</tool_response>",
		},
		{
			label:    "nested duplicate IDs prevent sorting across entries and messages",
			messages: "[" + calls + `,{"role":"tool","content":[{"id":"a","output":[{"type":"tool_reference","name":"on_demand"}]},{"id":"z","output":["zero"]}]},{"role":"tool","id":"a","content":"again"}]`,
			tools:    rawTools, want: callText + observation + loaded + "<tool_response>zero</tool_response><tool_response>again</tool_response>",
		},
		{
			label:    "nested fallback handles empty null and mapping outputs",
			messages: `[{"role":"tool","content":[{"output":[]},{"output":null},{"output":{"field":7}},{"output":""}]}]`,
			want:     observation + "<tool_response></tool_response><tool_response></tool_response><tool_response>{'field': 7}</tool_response><tool_response></tool_response>",
		},
	}

	// Establish the publisher registry prefix from the same pinned template
	// with no messages. Its Go parity is exercised independently. The
	// publisher-only probes assert every byte of the appended transcript.
	input := []glmJinjaInput{{Messages: []any{}, Tools: json.RawMessage(rawTools)}}
	for _, tc := range cases {
		input = append(input, glmJinjaInput{
			Messages: json.RawMessage(tc.messages), Tools: json.RawMessage(tc.tools),
			GenerationPrompt: !tc.noGeneration, ClearThinking: &tc.clear,
		})
	}
	out := runGLMPublisherTemplate(t, path, "", input)
	if out[0].Error != "" {
		t.Fatal(out[0].Error)
	}
	registry := prefix + glmToolHeader + `{"name": "live", "description": "常時"}` + "\n" +
		`{"name": "null"}` + "\n" +
		`{"name": "zero"}` + "\n" +
		`{"name": "empty_string"}` + "\n" +
		`{"name": "empty_array"}` + "\n" +
		`{"name": "empty_object"}` + "\n" + glmToolFooter
	if out[0].Prompt != registry {
		t.Fatalf("publisher tool registry\ngot  %q\nwant %q", out[0].Prompt, registry)
	}
	for i, tc := range cases {
		t.Run(tc.label, func(t *testing.T) {
			if out[i+1].Error != "" {
				t.Fatal(out[i+1].Error)
			}
			want := prefix
			if tc.tools != "" {
				want = out[0].Prompt
			}
			want += tc.want
			if !tc.noGeneration {
				want += generation
			}
			if got := out[i+1].Prompt; got != want {
				t.Fatalf("publisher output\ngot  %q\nwant %q", got, want)
			}
		})
	}
}
