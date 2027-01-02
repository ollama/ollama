package parsers

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/tokenizer"
)

func TestDeepSeekV41ParserEverySplit(t *testing.T) {
	const output = "Reasoning</think>Checking\n\n<｜DSML｜ calls>\n" +
		"<｜DSML｜ invoke name=\"calendar::find\">\n" +
		"<｜DSML｜ parameter name=\"date\" string=\"true\">tomorrow</｜DSML｜ parameter>\n" +
		"<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n" +
		"</｜DSML｜ invoke>\n" +
		"<｜DSML｜ invoke name=\"calendar::find\">\n" +
		"<｜DSML｜ parameter name=\"filters\" string=\"false\">{\"private\": false}</｜DSML｜ parameter>\n" +
		"</｜DSML｜ invoke>\n</｜DSML｜ calls>"
	for split := range len(output) + 1 {
		p := &DeepSeekV41Parser{}
		p.Init(nil, nil, nil)
		if got := p.ThinkingClose(); len(got) != 1 || got[0] != "</think>" {
			t.Fatalf("split %d: thinking close = %v", split, got)
		}
		content, thinking, calls, err := p.Add(output[:split], false)
		if err != nil {
			t.Fatalf("split %d first chunk: %v", split, err)
		}
		moreContent, moreThinking, moreCalls, err := p.Add(output[split:], true)
		if err != nil {
			t.Fatalf("split %d final chunk: %v", split, err)
		}
		if got := content + moreContent; got != "Checking" {
			t.Fatalf("split %d: content = %q", split, got)
		}
		if got := thinking + moreThinking; got != "Reasoning" {
			t.Fatalf("split %d: thinking = %q", split, got)
		}
		calls = append(calls, moreCalls...)
		if len(calls) != 2 || calls[0].Function.Index != 0 || calls[1].Function.Index != 1 ||
			calls[0].Function.Name != "calendar::find" || calls[1].Function.Name != "calendar::find" {
			t.Fatalf("split %d: calls = %+v", split, calls)
		}
		if date, _ := calls[0].Function.Arguments.Get("date"); date != "tomorrow" {
			t.Fatalf("split %d: date = %v", split, date)
		}
		if limit, _ := calls[0].Function.Arguments.Get("limit"); limit != json.Number("2") {
			t.Fatalf("split %d: limit = %v", split, limit)
		}
		if filters, _ := calls[1].Function.Arguments.Get("filters"); !equalDeepSeek41JSON(filters, map[string]any{"private": false}) {
			t.Fatalf("split %d: filters = %v", split, filters)
		}
	}
}

func equalDeepSeek41JSON(a, b any) bool {
	x, errX := json.Marshal(a)
	y, errY := json.Marshal(b)
	return errX == nil && errY == nil && string(x) == string(y)
}

func TestDeepSeekV41ParserChatAndIncompleteCall(t *testing.T) {
	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	if len(p.ThinkingClose()) != 0 {
		t.Fatal("chat mode must start in content")
	}
	content, thinking, calls, err := p.Add("Hello", true)
	if err != nil || content != "Hello" || thinking != "" || len(calls) != 0 {
		t.Fatalf("chat response = %q, %q, %v, %v", content, thinking, calls, err)
	}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	if _, _, _, err := p.Add("<｜DSML｜ calls><｜DSML｜ invoke name=\"x\">", true); err == nil {
		t.Fatal("incomplete tool block accepted")
	}
}

func TestDeepSeekV41ParserDecodedToolToken(t *testing.T) {
	tok, err := tokenizer.LoadFromBytes([]byte(`{
		"model":{"type":"BPE","vocab":{},"merges":[]},
		"added_tokens":[{"id":0,"content":"｜DSML｜","special":true}]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	text := "<" + tok.Decode([]int32{0}) + " calls><" + tok.Decode([]int32{0}) + " invoke name=\"clock\"></" +
		tok.Decode([]int32{0}) + " invoke></" + tok.Decode([]int32{0}) + " calls>"
	content, thinking, calls, err := p.Add(text, true)
	if err != nil || content != "" || thinking != "" || len(calls) != 1 || calls[0].Function.Name != "clock" {
		t.Fatalf("decoded tool call = %q, %q, %+v, %v", content, thinking, calls, err)
	}
}

func TestDeepSeekV41ParserByteByByte(t *testing.T) {
	const output = "thought</think>Answer\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"clock\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, nil)
	var content, thinking string
	var calls []api.ToolCall
	for i := range len(output) {
		chunkContent, chunkThinking, chunkCalls, err := p.Add(output[i:i+1], i == len(output)-1)
		if err != nil {
			t.Fatalf("byte %d: %v", i, err)
		}
		content += chunkContent
		thinking += chunkThinking
		calls = append(calls, chunkCalls...)
	}
	if content != "Answer" || thinking != "thought" || len(calls) != 1 || calls[0].Function.Name != "clock" {
		t.Fatalf("parsed = content %q, thinking %q, calls %+v", content, thinking, calls)
	}
}

func TestDeepSeekV41ParserStreamedCallsAndReset(t *testing.T) {
	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	if _, _, _, err := p.Add("<｜DSML｜ calls><｜DSML｜ invoke name=\"stale\">", false); err != nil {
		t.Fatalf("partial call: %v", err)
	}

	// Reinitializing must discard the unfinished buffered block.
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	chunks := []string{
		"<｜DSML｜ calls><｜DSML｜ invoke name=\"first\">",
		"<｜DSML｜ parameter name=\"data\" string=\"true\">hello ",
		"world</｜DSML｜ parameter></｜DSML｜ invoke></｜DSM",
		"L｜ calls> between <｜DSML｜ calls>",
		"<｜DSML｜ invoke name=\"second\"><｜DSML｜ parameter name=\"data\" string=\"true\">ok",
		"</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
	}
	var content string
	var calls []api.ToolCall
	for i, chunk := range chunks {
		c, _, cs, err := p.Add(chunk, i == len(chunks)-1)
		if err != nil {
			t.Fatalf("chunk %d: %v", i, err)
		}
		content += c
		calls = append(calls, cs...)
	}
	if content != " between " {
		t.Fatalf("content = %q, want %q", content, " between ")
	}
	if len(calls) != 2 {
		t.Fatalf("calls len = %d, want 2: %+v", len(calls), calls)
	}
	if calls[0].Function.Index != 0 || calls[0].Function.Name != "first" {
		t.Fatalf("first call = %+v", calls[0].Function)
	}
	if v, _ := calls[0].Function.Arguments.Get("data"); v != "hello world" {
		t.Fatalf("first arg = %v, want %q", v, "hello world")
	}
	if calls[1].Function.Index != 1 || calls[1].Function.Name != "second" {
		t.Fatalf("second call = %+v", calls[1].Function)
	}
	if v, _ := calls[1].Function.Arguments.Get("data"); v != "ok" {
		t.Fatalf("second arg = %v, want %q", v, "ok")
	}
}

func BenchmarkDeepSeekV41Parser(b *testing.B) {
	arg := strings.Repeat("line", 1024)
	call := "</think><｜DSML｜ calls><｜DSML｜ invoke name=\"write\"><｜DSML｜ parameter name=\"data\" string=\"true\">" + arg + "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
	for _, tc := range []struct {
		name, input string
		step        int
	}{
		{"text", "</think>" + arg, 4},
		{"whole", call, len(call)},
		{"stream", call, 4},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				p := &DeepSeekV41Parser{}
				p.Init(nil, nil, nil)
				for i := 0; i < len(tc.input); i += tc.step {
					end := min(i+tc.step, len(tc.input))
					_, _, calls, err := p.Add(tc.input[i:end], end == len(tc.input))
					if err != nil {
						b.Fatal(err)
					}
					if end == len(tc.input) && tc.input == call {
						if len(calls) != 1 {
							b.Fatal("missing tool call")
						}
						if v, _ := calls[0].Function.Arguments.Get("data"); v != arg {
							b.Fatal("wrong argument")
						}
					}
				}
			}
		})
	}
}
