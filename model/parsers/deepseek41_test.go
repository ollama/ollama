package parsers

import (
	"encoding/json"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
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
		if limit, _ := calls[0].Function.Arguments.Get("limit"); limit != float64(2) {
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

func TestDeepSeekV41OuterMarkersInParameter(t *testing.T) {
	const text = "before </｜DSML｜ invoke> and </｜DSML｜ calls> after"
	const block = "<｜DSML｜ calls>\u3000" +
		"<｜DSML｜ invoke name=\"say\">" +
		"<｜DSML｜ parameter name=\"text\" string=\"true\">" + text + "</｜DSML｜ parameter>" +
		"<｜DSML｜ parameter name=\"filters\" string=\"false\">{\"text\":\"" + text + "\"}</｜DSML｜ parameter>" +
		"</｜DSML｜ invoke>" +
		"<｜DSML｜ invoke name=\"next\"></｜DSML｜ invoke>"
	const closing = "</｜DSML｜ calls>"
	const input = "Lead." + block + closing + "Tail."
	think := &api.ThinkValue{Value: false}
	check := func(t *testing.T, chunks []string) {
		t.Helper()
		p := &DeepSeekV41Parser{}
		p.Init(nil, nil, think)
		var content string
		var calls []api.ToolCall
		for i, chunk := range chunks {
			got, thought, parsed, err := p.Add(chunk, i == len(chunks)-1)
			if err != nil || thought != "" {
				t.Fatalf("chunk %d: thinking=%q error=%v", i, thought, err)
			}
			content += got
			if len(parsed) != 0 && len(parsed) != 2 {
				t.Fatalf("chunk %d emitted part of the block: %v", i, parsed)
			}
			calls = append(calls, parsed...)
		}
		if content != "Lead.Tail." || len(calls) != 2 {
			t.Fatalf("content=%q calls=%v", content, calls)
		}
		first, second := calls[0].Function, calls[1].Function
		if first.Name != "say" || first.Index != 0 || second.Name != "next" || second.Index != 1 {
			t.Fatalf("calls=%+v", calls)
		}
		if got, _ := first.Arguments.Get("text"); got != text {
			t.Fatalf("text=%#v, want %q", got, text)
		}
		if got, _ := first.Arguments.Get("filters"); !equalDeepSeek41JSON(got, map[string]any{"text": text}) {
			t.Fatalf("filters=%#v", got)
		}
	}
	for split := 0; split <= len(input); split++ {
		check(t, []string{input[:split], input[split:]})
	}
	chunks := make([]string, len(input)+1)
	for i := range len(input) {
		chunks[i] = input[i : i+1]
	}
	check(t, chunks)

	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, think)
	if _, _, calls, err := p.Add(block, false); err != nil || len(calls) != 0 {
		t.Fatalf("incomplete block emitted calls=%v error=%v", calls, err)
	}
	if _, _, calls, err := p.Add("", true); err == nil || len(calls) != 0 {
		t.Fatalf("incomplete block at EOF returned calls=%v error=%v", calls, err)
	}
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

func TestDeepSeekV41RejectsParameterWithoutType(t *testing.T) {
	const block = "<｜DSML｜ calls><｜DSML｜ invoke name=\"say\">" +
		"<｜DSML｜ parameter name=\"text\">first</｜DSML｜ parameter></｜DSML｜ invoke>" +
		"<｜DSML｜ invoke name=\"next\"><｜DSML｜ parameter name=\"text\" string=\"true\">second</｜DSML｜ parameter>" +
		"</｜DSML｜ invoke></｜DSML｜ calls>"
	p := &DeepSeekV41Parser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	if _, _, calls, err := p.Add(block, true); len(calls) != 0 || err == nil {
		t.Fatalf("malformed block returned calls=%v error=%v", calls, err)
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
