package renderers

import (
	"encoding/json"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

// TestGlimmerPrompts compares the renderer with prompts from the publisher's
// templates. VERIFY_JINJA2=1 renders them again, with the python3 on PATH.
func TestGlimmerPrompts(t *testing.T) {
	const file = "testdata/glimmer_prompts.json"
	if os.Getenv("VERIFY_JINJA2") != "" {
		if out, err := exec.CommandContext(t.Context(), "python3", "-c", glimmerVerify, file).CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name, Renderer, Prompt string
		Messages               []api.Message
		Tools                  []api.Tool
		Think                  *api.ThinkValue
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		t.Run(c.Renderer+"/"+c.Name, func(t *testing.T) {
			r := rendererForName(c.Renderer).(*GlimmerRenderer)
			r.currentDate = "2026-07-29"
			got, err := r.Render(c.Messages, c.Tools, c.Think)
			if err != nil {
				t.Fatal(err)
			}
			if got != c.Prompt {
				t.Errorf("got  %q\nwant %q", got, c.Prompt)
			}
		})
	}
}

// The 1.5 template puts the space in every <|, <image> and <video> instead.
const glimmerVerify = `
import json, re, sys
from transformers.utils.chat_template_utils import _compile_jinja_template
for case in json.load(open(sys.argv[1])):
    v15 = case["renderer"] == "glimmer-1.5"
    source = open("testdata/glimmer%s_chat_template.jinja" % ("15" if v15 else "")).read()
    template = _compile_jinja_template(source)
    if v15:
        start, last = source.index("| replace('<|', '< |')"), "| replace('<video>', '< video>')"
        template.environment.filters["tokens"] = lambda s: re.sub(r"<( *\\*\|[^\s<>]{1,64}\|>|\|[a-z0-9_]*\|?\Z)", r"< \1", s)
        template = template.environment.from_string(source[:start] + "| tokens" + source[source.index(last) + len(last):])
    messages = []
    for m in case["messages"]:
        content = m["content"]
        if "images" in m:
            content = [{"type": "image"}] * len(m["images"]) + [{"type": "text", "text": content}]
        messages.append({**m, "content": content, "reasoning_content": m.get("thinking"), "name": m.get("tool_name")})
    strength = case.get("think")
    if strength is False:
        strength = "low" if v15 else "none"
    prompt = template.render(messages=messages, tools=case.get("tools"), bos_token="<|begin_of_text|>", add_generation_prompt=True,
        current_date="2026-07-29", **({"reasoning_effort" if v15 else "reasoning_strength": strength} if strength else {}))
    if prompt != case["prompt"]:
        sys.exit("%s/%s: template wrote %r" % (case["renderer"], case["name"], prompt))
`

// A system message that already states the date keeps the prompt identical
// from one day to the next, so a prompt cache can still match after midnight.
func TestGlimmerSystemDate(t *testing.T) {
	for _, content := range []string{
		"You are helpful.\nCurrent date: 2026-12-27.",
		"You are helpful.\nCURRENT DATE: 2026-12-27.",
	} {
		r := GlimmerRenderer{v15: true, currentDate: "2026-07-29"}
		got, err := r.Render([]api.Message{{Role: "system", Content: content}, {Role: "user", Content: "Hello"}}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if want := "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n" + content; !strings.HasPrefix(got, glimmerBOS+want) {
			t.Errorf("got %q, want prefix %q", got, glimmerBOS+want)
		}
		if strings.Contains(got, "Current date: 2026-07-29.") {
			t.Errorf("renderer wrote its own date: %q", got)
		}
	}

	r := GlimmerRenderer{v15: true, currentDate: "2026-07-29"}
	got, err := r.Render([]api.Message{{Role: "system", Content: "You are helpful."}, {Role: "user", Content: "Hello"}}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "\n\nCurrent date: 2026-07-29.\n\nYou are helpful.") {
		t.Errorf("renderer did not write the date: %q", got)
	}
}

func TestGlimmerReasoningStrength(t *testing.T) {
	for renderer, levels := range map[string]map[any]string{
		"glimmer":     {nil: "high", true: "high", false: "none", "none": "none", "minimal": "low", "medium": "medium", "xhigh": "max", "ultra": "max"},
		"glimmer-1.5": {nil: "512", true: "512", false: "8", "low": "8", "medium": "32", "high": "256", "xhigh": "512"},
	} {
		for level, want := range levels {
			var think *api.ThinkValue
			if level != nil {
				think = &api.ThinkValue{Value: level}
			}
			// As the server does.
			think = ResolveThinking(think, ThinkingForRenderer(renderer))
			got, err := RenderWithRenderer(renderer, []api.Message{{Role: "user", Content: "Hello"}}, nil, think)
			if err != nil || !strings.Contains(got, "\n\nReasoning strength: "+want+".\n") {
				t.Errorf("%s: think %v: want %s in %q, error %v", renderer, level, want, got, err)
			}
		}
	}
}

func TestGlimmerToolResults(t *testing.T) {
	call := func(id, name string) api.ToolCall {
		return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name}}
	}
	got, err := RenderWithRenderer("glimmer-1.5", []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{call("1", "read"), call("2", "user"), call("3", "read")}},
		{Role: "tool", ToolCallID: "3", Content: "third"},
		{Role: "tool", ToolCallID: "2", Content: "second"},
		{Role: "tool", ToolCallID: "1", Content: "first", Images: []api.ImageData{{1}}},
		{Role: "tool", ToolCallID: "1", Content: " part"},
		{Role: "tool", ToolCallID: "4", Content: "unknown"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Results of calls to the same tool have only their order to tell them apart.
	want := `to=user.user<|message|><atem:function_calls>
<atem:invoke name="user.user">
</atem:invoke>
</atem:function_calls><|eom|><|start|>assistant to=read<|message|><atem:function_calls>
<atem:invoke name="read">
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool read<|message|><tool_output name="read">
<|patch|>first part
</tool_output><|eot|><|start|>tool user.user<|message|><tool_output name="user.user">
second
</tool_output><|eot|><|start|>tool read<|message|><tool_output name="read">
third
</tool_output><|eot|><|start|>tool 4<|message|><tool_output name="4">
unknown
</tool_output><|eot|><|start|>assistant`
	if !strings.HasSuffix(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}

	// One that has several results in between others stays where it is.
	got, err = RenderWithRenderer("glimmer-1.5", []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{call("1", "read"), call("2", "read"), call("3", "read")}},
		{Role: "tool", ToolCallID: "3", Content: "third"},
		{Role: "tool", ToolCallID: "1", Content: "first"},
		{Role: "tool", ToolCallID: "2", Content: "second"},
		{Role: "tool", ToolCallID: "1", Content: "more"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	var order []string
	for _, m := range regexp.MustCompile(`(\w+)\n</tool_output>`).FindAllStringSubmatch(got, -1) {
		order = append(order, m[1])
	}
	if want := []string{"second", "first", "third", "more"}; !slices.Equal(order, want) {
		t.Errorf("got %v, want %v", order, want)
	}
}

// A tool can have the name of one of the model's other recipients, and another
// tool the name that it's given instead.
func TestGlimmerReservedNames(t *testing.T) {
	for _, renderer := range []string{"glimmer", "glimmer-1.5"} {
		for _, name := range []string{"self", "user", "commentary"} {
			for _, names := range [][]string{{name}, {name, name + "." + name}, {name + "." + name + "." + name, name + "." + name, name}} {
				var tools []api.Tool
				var calls []api.ToolCall
				messages := []api.Message{{Role: "user", Content: "Go"}, {Role: "assistant"}}
				for i, name := range names {
					tools = append(tools, api.Tool{Function: api.ToolFunction{Name: name}})
					calls = append(calls, api.ToolCall{ID: strconv.Itoa(i), Function: api.ToolCallFunction{Name: name}})
					messages = append(messages, api.Message{Role: "tool", ToolCallID: strconv.Itoa(i), Content: "ok"})
				}
				messages[1].ToolCalls = calls
				prompt, err := RenderWithRenderer(renderer, messages, tools, nil)
				if err != nil {
					t.Fatal(err)
				}
				system, turn, _ := strings.Cut(prompt, "Go<|eot|><|start|>assistant")
				turn, results, _ := strings.Cut(turn, "<|start|>tool ")

				p := parsers.ParserForName("glimmer")
				p.Init(tools, nil, nil)
				_, _, got, err := p.Add(turn, true)
				if err != nil || len(got) != len(names) {
					t.Fatalf("%s: got calls %v, error %v", renderer, got, err)
				}
				for i, m := range regexp.MustCompile(`to=(\S+)<\|message\|>`).FindAllStringSubmatch(turn, -1) {
					if got[i].Function.Name != names[i] {
						t.Errorf("%s: call to %s is to %s", renderer, names[i], got[i].Function.Name)
					}
					if strings.Count(system, `"name": "`+m[1]+`", "description": "", "parameters"`) != 1 || !strings.Contains("<|start|>tool "+results, "<|start|>tool "+m[1]+`<|message|><tool_output name="`+m[1]+`">`) {
						t.Errorf("%s: %s is %s only in its call: %q", renderer, names[i], m[1], prompt)
					}
				}
			}
		}
	}
}

func TestGlimmerImageTags(t *testing.T) {
	r := GlimmerRenderer{useImgTags: true, v15: true}
	messages := []api.Message{
		{Role: "user", Content: "explain [img-file]", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "checking [img-0] [img-1]"},
		{Role: "user", Content: "and [img] or [img-0]", Images: []api.ImageData{{2}, {3}}},
	}
	// The runner takes any [img-N] in a prompt without offsets as an image.
	got, err := r.Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"<|message|>[img-0]explain [img-file]<|eot|>", "<|message|>checking [ img-0] [ img-1]<|eot|>", "<|message|>[img-2]and [img-1] or [ img-0]<|eot|>"} {
		if !strings.Contains(got, want) {
			t.Errorf("want %q in %q", want, got)
		}
	}
	got, offsets, err := RenderGlimmer15WithImages(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for id, want := range []string{"[img-0]explain", "[img-1] or [img-0]", "[img-2]and"} {
		if !slices.Equal(offsets[id], []int{strings.Index(got, want)}) {
			t.Errorf("image %d: offsets %v, want %q in %q", id, offsets[id], want, got)
		}
	}
}

// TestGlimmerRoundTrip writes the parser's own source in calls and text. The
// next prompt repeats what the model wrote, so it has to come back the same.
func TestGlimmerRoundTrip(t *testing.T) {
	for _, name := range []string{"glimmer.go", "glimmer_call.go", "glimmer_test.go"} {
		data, err := os.ReadFile("../parsers/" + name)
		if err != nil {
			t.Fatal(err)
		}
		source := string(data)
		args := api.NewToolCallFunctionArguments()
		args.Set("path", name+"<|eom")
		args.Set("options", map[string]any{"head": source[:2000], "mode": 420})
		args.Set("content", source)
		want := api.Message{Role: "assistant", Thinking: "Writing <|eom|>.\n", Content: "Writing `<|eot|>`.", ToolCalls: []api.ToolCall{
			{Function: api.ToolCallFunction{Name: "write", Arguments: args}},
			{Function: api.ToolCallFunction{Name: "write", Index: 1, Arguments: args}},
		}}
		var tools []api.Tool
		if err := json.Unmarshal([]byte(`[{"function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"options":{"type":"object"},"content":{"type":"string"}}}}}]`), &tools); err != nil {
			t.Fatal(err)
		}
		prompt, err := RenderWithRenderer("glimmer-1.5", []api.Message{{Role: "user", Content: "Go"}, want}, tools, nil)
		if err != nil {
			t.Fatal(err)
		}
		_, turn, _ := strings.Cut(prompt, "Go<|eot|><|start|>assistant")
		p := parsers.ParserForName("glimmer")
		p.Init(tools, nil, nil)
		var got api.Message
		got.Content, got.Thinking, got.ToolCalls, err = p.Add(strings.TrimSuffix(turn, "<|start|>assistant"), true)
		if err != nil {
			t.Fatal(err)
		}
		got.Role = "assistant"
		a, _ := json.Marshal(got)
		b, _ := json.Marshal(want)
		for i := range min(len(a), len(b)) {
			if a[i] != b[i] {
				t.Fatalf("%s: got %q, want %q", name, a[i:min(len(a), i+80)], b[i:min(len(b), i+80)])
			}
		}
		if len(a) != len(b) {
			t.Fatalf("%s: got %d bytes, want %d", name, len(a), len(b))
		}
	}
}
