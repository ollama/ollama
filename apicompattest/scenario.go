// Package apicompattest runs the same scripted model outputs through the
// OpenAI- and Anthropic-compatible endpoints and checks each response against
// the rules of its API. It is a test helper with no API stability promise.
package apicompattest

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
)

const (
	Model        = "test-model"
	ErrorMessage = "model runner has unexpectedly stopped"
)

var createdAt = time.Date(2026, time.January, 2, 3, 4, 5, 0, time.UTC)

type Kind int

const (
	Text Kind = iota
	Thinking
	ToolCall
)

func (k Kind) String() string {
	switch k {
	case Text:
		return "text"
	case Thinking:
		return "thinking"
	case ToolCall:
		return "tool"
	default:
		return fmt.Sprintf("Kind(%d)", int(k))
	}
}

// Segment is a run of model output of one kind.
type Segment struct {
	Kind   Kind
	Chunks []string // text or thinking, one string per streamed chunk
	Call   api.ToolCall
}

type Ending int

const (
	Stop Ending = iota
	Length
	// Error fails after the first chunk: in-band when streaming, HTTP 500 otherwise.
	Error
)

func (e Ending) String() string {
	switch e {
	case Stop:
		return "stop"
	case Length:
		return "length"
	case Error:
		return "error"
	default:
		return fmt.Sprintf("Ending(%d)", int(e))
	}
}

type Chunking int

const (
	Separate Chunking = iota
	// Merged puts neighboring output in one chunk where that keeps its order
	// (thinking, then text, then tool calls), as some parsers send it.
	Merged
)

type Scenario struct {
	Name     string
	Segments []Segment
	Ending   Ending
	Chunking Chunking
}

// Follows reports whether a segment of kind b comes right after one of kind a.
func (s Scenario) Follows(a, b Kind) bool {
	for i := 1; i < len(s.Segments); i++ {
		if s.Segments[i-1].Kind == a && s.Segments[i].Kind == b {
			return true
		}
	}
	return false
}

func (s Scenario) Has(kind Kind) bool {
	for _, segment := range s.Segments {
		if segment.Kind == kind {
			return true
		}
	}
	return false
}

// Stream returns the chunks a streaming backend sends.
func (s Scenario) Stream() []api.ChatResponse {
	var chunks []api.ChatResponse
	lastOrder := -1
	add := func(kind Kind, message api.Message) {
		order := fieldOrder(kind)
		if s.Chunking == Merged && len(chunks) > 0 && (order > lastOrder || kind == ToolCall && lastOrder == order) {
			previous := &chunks[len(chunks)-1].Message
			previous.Thinking += message.Thinking
			previous.Content += message.Content
			previous.ToolCalls = append(previous.ToolCalls, message.ToolCalls...)
		} else {
			chunks = append(chunks, newChunk(message))
		}
		lastOrder = order
	}

	for _, segment := range s.Segments {
		switch segment.Kind {
		case Text:
			for _, text := range segment.Chunks {
				add(Text, api.Message{Role: "assistant", Content: text})
			}
		case Thinking:
			for _, thinking := range segment.Chunks {
				add(Thinking, api.Message{Role: "assistant", Thinking: thinking})
			}
		case ToolCall:
			add(ToolCall, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{segment.Call}})
		}
	}

	if s.Ending != Error {
		done := newChunk(api.Message{Role: "assistant"})
		done.Done = true
		done.DoneReason = s.doneReason()
		done.PromptEvalCount = 10
		done.EvalCount = len(chunks)
		chunks = append(chunks, done)
	}

	// Chunks are a second apart, so a converter that stamps each event with
	// the chunk's time instead of the first one is caught.
	for i := range chunks {
		chunks[i].CreatedAt = createdAt.Add(time.Duration(i) * time.Second)
	}
	return chunks
}

// Final returns the single response a non-streaming backend sends.
func (s Scenario) Final() api.ChatResponse {
	stream := s.Stream()
	response := newChunk(api.Message{Role: "assistant"})
	response.CreatedAt = createdAt
	for _, chunk := range stream {
		response.Message.Content += chunk.Message.Content
		response.Message.Thinking += chunk.Message.Thinking
		response.Message.ToolCalls = append(response.Message.ToolCalls, chunk.Message.ToolCalls...)
	}
	response.Done = true
	response.DoneReason = s.doneReason()
	response.PromptEvalCount = 10
	response.EvalCount = len(stream)
	return response
}

// fieldOrder is the order a chunk's fields are read in.
func fieldOrder(kind Kind) int {
	switch kind {
	case Thinking:
		return 0
	case Text:
		return 1
	default:
		return 2
	}
}

func (s Scenario) canMerge() bool {
	for i := 1; i < len(s.Segments); i++ {
		before, after := s.Segments[i-1].Kind, s.Segments[i].Kind
		if fieldOrder(after) > fieldOrder(before) || before == ToolCall && after == ToolCall {
			return true
		}
	}
	return false
}

func (s Scenario) doneReason() string {
	if s.Ending == Length {
		return "length"
	}
	return "stop"
}

func newChunk(message api.Message) api.ChatResponse {
	return api.ChatResponse{Model: Model, Message: message}
}

// Output is what a client assembles from a response, in any API.
type Output struct {
	Text      string
	Thinking  string
	ToolCalls []Call
}

type Call struct {
	Name      string
	Arguments string // canonical JSON
}

func (s Scenario) Want() Output {
	var want Output
	for _, segment := range s.Segments {
		switch segment.Kind {
		case Text:
			want.Text += strings.Join(segment.Chunks, "")
		case Thinking:
			want.Thinking += strings.Join(segment.Chunks, "")
		case ToolCall:
			args, err := json.Marshal(segment.Call.Function.Arguments)
			if err != nil {
				panic(err)
			}
			canonical, err := canonicalJSON(string(args))
			if err != nil {
				panic(err)
			}
			want.ToolCalls = append(want.ToolCalls, Call{Name: segment.Call.Function.Name, Arguments: canonical})
		}
	}
	return want
}

// itemKinds returns the blocks or items a client should see, in order.
func (s Scenario) itemKinds() []Kind {
	var kinds []Kind
	for i, segment := range s.Segments {
		if i > 0 && segment.Kind != ToolCall && s.Segments[i-1].Kind == segment.Kind {
			continue
		}
		kinds = append(kinds, segment.Kind)
	}
	return kinds
}

// segmentBuilder gives every segment distinct content, so output assembled
// from the wrong chunks or in the wrong order does not match.
type segmentBuilder struct {
	texts, thoughts, calls int
}

func (b *segmentBuilder) text() Segment {
	b.texts++
	return Segment{Kind: Text, Chunks: []string{fmt.Sprintf("text %d, ", b.texts), "part 2. "}}
}

func (b *segmentBuilder) thinking() Segment {
	b.thoughts++
	return Segment{Kind: Thinking, Chunks: []string{fmt.Sprintf("thought %d, ", b.thoughts), "part 2. "}}
}

func (b *segmentBuilder) toolCall() Segment {
	index := b.calls
	b.calls++
	args := api.NewToolCallFunctionArguments()
	name := "get_weather"
	if index%2 == 0 {
		args.Set("location", fmt.Sprintf("City %d", b.calls))
	} else {
		name = "get_time"
		args.Set("timezone", fmt.Sprintf("Zone %d", b.calls))
	}
	return Segment{Kind: ToolCall, Call: api.ToolCall{
		ID:       fmt.Sprintf("call_%d", b.calls),
		Function: api.ToolCallFunction{Index: index, Name: name, Arguments: args},
	}}
}

func New(name string, ending Ending, kinds ...Kind) Scenario {
	var builder segmentBuilder
	s := Scenario{Name: name, Ending: ending}
	for _, kind := range kinds {
		switch kind {
		case Text:
			s.Segments = append(s.Segments, builder.text())
		case Thinking:
			s.Segments = append(s.Segments, builder.thinking())
		case ToolCall:
			s.Segments = append(s.Segments, builder.toolCall())
		}
	}
	return s
}

// Named returns hand-picked scenarios, mostly sequences that broke a converter before.
func Named() []Scenario {
	numbers := New("tool_argument_numbers", Stop, ToolCall)
	args := &numbers.Segments[0].Call.Function.Arguments
	args.Set("limit", json.Number("1e400"))
	args.Set("items", []any{map[string]any{"id": json.Number("9007199254740993"), "weight": json.Number("-1e400")}})

	return []Scenario{
		numbers,
		New("empty", Stop),
		New("text", Stop, Text),
		New("thinking_text", Stop, Thinking, Text),
		New("text_thinking", Stop, Text, Thinking),
		New("text_tool", Stop, Text, ToolCall),
		New("thinking_tool", Stop, Thinking, ToolCall),
		New("thinking_text_thinking", Stop, Thinking, Text, Thinking),
		New("tool_text", Stop, ToolCall, Text),
		New("two_tools", Stop, ToolCall, ToolCall),
		New("thinking_two_tools", Stop, Thinking, ToolCall, ToolCall),
		New("text_length", Length, Text),
		New("text_error", Error, Text),
		New("thinking_error", Error, Thinking),
		New("tool_error", Error, ToolCall),
		merged(New("thinking_text_same_chunk", Stop, Thinking, Text)),
		merged(New("text_tool_same_chunk", Stop, Text, ToolCall)),
		merged(New("two_tools_same_chunk", Stop, ToolCall, ToolCall)),
	}
}

func merged(s Scenario) Scenario {
	s.Chunking = Merged
	return s
}

// Generate returns every ordering of up to maxSegments segments, with each
// ending, plus a merged version where that changes the chunks.
func Generate(maxSegments int) []Scenario {
	var orderings [][]Kind
	var extend func(ordering []Kind)
	extend = func(ordering []Kind) {
		if len(ordering) > 0 {
			orderings = append(orderings, ordering)
		}
		if len(ordering) == maxSegments {
			return
		}
		for _, kind := range []Kind{Text, Thinking, ToolCall} {
			// Back-to-back text or thinking is just one longer segment.
			if len(ordering) > 0 && kind != ToolCall && ordering[len(ordering)-1] == kind {
				continue
			}
			extend(append(append([]Kind(nil), ordering...), kind))
		}
	}
	extend(nil)

	var scenarios []Scenario
	for _, ordering := range orderings {
		names := make([]string, len(ordering))
		for i, kind := range ordering {
			names[i] = kind.String()
		}
		for _, ending := range []Ending{Stop, Length, Error} {
			s := New("gen_"+strings.Join(names, "_")+"_"+ending.String(), ending, ordering...)
			scenarios = append(scenarios, s)
			if s.canMerge() {
				s.Name += "_merged"
				scenarios = append(scenarios, merged(s))
			}
		}
	}
	return scenarios
}

// Scenarios returns the named scenarios and every ordering of up to four segments.
func Scenarios() []Scenario {
	return append(Named(), Generate(4)...)
}
