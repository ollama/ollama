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

func TestDeepSeekV41ToolIntegerPrecision(t *testing.T) {
	p := ParserForName("deepseek-v41")
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	const start = `<｜DSML｜ calls><｜DSML｜ invoke name="lookup">` +
		`<｜DSML｜ parameter name="id" string="false">900719925474099`
	const end = `3</｜DSML｜ parameter>` +
		`<｜DSML｜ parameter name="filter" string="false">{"ids":[9007199254740992,9007199254740993,-9223372036854775807]}</｜DSML｜ parameter>` +
		`<｜DSML｜ parameter name="label" string="true">9007199254740993</｜DSML｜ parameter>` +
		`</｜DSML｜ invoke></｜DSML｜ calls>`

	if _, _, calls, err := p.Add(start, false); err != nil || len(calls) != 0 {
		t.Fatalf("partial call = %v, %v", calls, err)
	}
	_, _, calls, err := p.Add(end, true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("calls = %v, %v", calls, err)
	}
	args := calls[0].Function.Arguments
	if id, _ := args.Get("id"); id != json.Number("9007199254740993") {
		t.Errorf("id = %v (%T)", id, id)
	}
	if label, _ := args.Get("label"); label != "9007199254740993" {
		t.Errorf("label = %v (%T)", label, label)
	}
	filter, _ := args.Get("filter")
	want := map[string]any{"ids": []int64{9007199254740992, 9007199254740993, -9223372036854775807}}
	if !equalDeepSeek41JSON(filter, want) {
		t.Errorf("filter = %v, want %v", filter, want)
	}
}

func TestDeepSeekV41RejectsInvalidNumbers(t *testing.T) {
	for _, raw := range []string{"1 2", "1e400", "[1e400]"} {
		p := ParserForName("deepseek-v41")
		p.Init(nil, nil, &api.ThinkValue{Value: false})
		input := `<｜DSML｜ calls><｜DSML｜ invoke name="lookup">` +
			`<｜DSML｜ parameter name="id" string="false">` + raw + `</｜DSML｜ parameter>` +
			`</｜DSML｜ invoke></｜DSML｜ calls>`
		if _, _, _, err := p.Add(input, true); err == nil {
			t.Errorf("accepted invalid parameter %s", raw)
		}
	}
}
