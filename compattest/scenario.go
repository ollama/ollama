// Package compattest checks that the OpenAI- and Anthropic-compatible
// endpoints turn the same model output into a valid response in each format.
//
// A [Scenario] is a scripted sequence of model output: text, thinking and tool
// calls in a given order, ending in a stop, a length limit or an error after
// the first chunk. A test replays a scenario's chunks from a fake backend
// behind the endpoint under test, then checks the HTTP response with a
// [Format]. The checks are rules that hold for every scenario, such as unique
// block indexes, every opened block being closed, and streamed output that adds
// up to the same result as the non-streamed response, rather than exact
// expected event sequences. That way the same scenarios can run against every
// endpoint, and against any server that embeds these converters.
package compattest

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
)

// Model is the model name used in scenario chunks and requests.
const Model = "test-model"

// createdAt is when scenario responses start.
var createdAt = time.Date(2026, time.January, 2, 3, 4, 5, 0, time.UTC)

// ErrorMessage is the error a scenario ending in [Error] reports.
const ErrorMessage = "model runner has unexpectedly stopped"

// Kind is the kind of model output in a [Segment].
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

// Segment is one run of model output of a single kind.
type Segment struct {
	Kind Kind
	// Parts is the text or thinking of the segment, one streamed chunk per part.
	Parts []string
	// Tool is the call of a ToolCall segment, sent in one chunk.
	Tool api.ToolCall
}

// Ending is how a scenario ends.
type Ending int

const (
	// Stop ends with a done chunk whose done reason is "stop".
	Stop Ending = iota
	// Length ends with a done chunk whose done reason is "length".
	Length
	// Error fails after at least one chunk has been sent. A streaming backend
	// writes the error in-band; a non-streaming one answers HTTP 500.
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

// Chunking is how a scenario's output is split into streamed chunks.
type Chunking int

const (
	// Separate sends one kind of output per chunk.
	Separate Chunking = iota
	// Merged sends output of different kinds in one chunk where a model output
	// parser can: the end of a thinking segment with the text or tool calls
	// after it, the end of a text segment with the tool calls after it, and
	// back-to-back tool calls together. A chunk has no order between its
	// fields, so it only combines output that is already in thinking, text,
	// tool call order; text followed by thinking stays in separate chunks.
	Merged
)

// Scenario is a scripted model response.
type Scenario struct {
	Name     string
	Segments []Segment
	Ending   Ending
	Chunking Chunking
}

// Follows reports whether a segment of kind b comes right after a segment of
// kind a somewhere in the scenario.
func (s Scenario) Follows(a, b Kind) bool {
	for i := 1; i < len(s.Segments); i++ {
		if s.Segments[i-1].Kind == a && s.Segments[i].Kind == b {
			return true
		}
	}
	return false
}

// Has reports whether the scenario has a segment of kind k.
func (s Scenario) Has(k Kind) bool {
	for _, seg := range s.Segments {
		if seg.Kind == k {
			return true
		}
	}
	return false
}

// Chunks returns the chat responses a streaming backend sends, in order. For a
// scenario ending in [Error], the backend sends the error after these chunks.
func (s Scenario) Chunks() []api.ChatResponse {
	var chunks []api.ChatResponse
	last := -1 // rank of the latest kind of output in the last chunk
	add := func(k Kind, m api.Message) {
		if s.Chunking == Merged && len(chunks) > 0 && (rank(k) > last || k == ToolCall && last == rank(ToolCall)) {
			c := &chunks[len(chunks)-1].Message
			c.Thinking += m.Thinking
			c.Content += m.Content
			c.ToolCalls = append(c.ToolCalls, m.ToolCalls...)
		} else {
			chunks = append(chunks, chunk(m))
		}
		last = rank(k)
	}
	for _, seg := range s.Segments {
		switch seg.Kind {
		case Text:
			for _, p := range seg.Parts {
				add(Text, api.Message{Role: "assistant", Content: p})
			}
		case Thinking:
			for _, p := range seg.Parts {
				add(Thinking, api.Message{Role: "assistant", Thinking: p})
			}
		case ToolCall:
			add(ToolCall, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{seg.Tool}})
		}
	}
	if s.Ending != Error {
		done := chunk(api.Message{Role: "assistant"})
		done.Done = true
		done.DoneReason = s.doneReason()
		done.PromptEvalCount = 10
		done.EvalCount = len(chunks)
		chunks = append(chunks, done)
	}

	// The server stamps each chunk with the time it was produced. Space them a
	// second apart so a converter that reads the clock per chunk, instead of
	// keeping the first timestamp, shows up.
	for i := range chunks {
		chunks[i].CreatedAt = createdAt.Add(time.Duration(i) * time.Second)
	}
	return chunks
}

// Final returns the single chat response a non-streaming backend sends: the
// whole output gathered into one message. Scenarios ending in [Error] have
// none; the backend answers with an error instead.
func (s Scenario) Final() api.ChatResponse {
	r := chunk(api.Message{Role: "assistant"})
	r.CreatedAt = createdAt
	for _, c := range s.Chunks() {
		r.Message.Content += c.Message.Content
		r.Message.Thinking += c.Message.Thinking
		r.Message.ToolCalls = append(r.Message.ToolCalls, c.Message.ToolCalls...)
	}
	r.Done = true
	r.DoneReason = s.doneReason()
	r.PromptEvalCount = 10
	r.EvalCount = len(s.Chunks())
	return r
}

// rank orders kinds the way a chunk's fields are read: thinking, then text,
// then tool calls.
func rank(k Kind) int {
	switch k {
	case Thinking:
		return 0
	case Text:
		return 1
	default:
		return 2
	}
}

// merges reports whether [Merged] chunking puts any of the scenario's
// segments in a shared chunk.
func (s Scenario) merges() bool {
	for i := 1; i < len(s.Segments); i++ {
		a, b := s.Segments[i-1].Kind, s.Segments[i].Kind
		if rank(b) > rank(a) || a == ToolCall && b == ToolCall {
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

func chunk(m api.Message) api.ChatResponse {
	return api.ChatResponse{Model: Model, Message: m}
}

// Output is what a client should end up with, whatever the format.
type Output struct {
	Text      string
	Thinking  string
	ToolCalls []Call
}

// Call is a tool call with its arguments as canonical JSON.
type Call struct {
	Name      string
	Arguments string
}

// Want returns the output a client should assemble from a response to s.
func (s Scenario) Want() Output {
	var o Output
	for _, seg := range s.Segments {
		switch seg.Kind {
		case Text:
			o.Text += strings.Join(seg.Parts, "")
		case Thinking:
			o.Thinking += strings.Join(seg.Parts, "")
		case ToolCall:
			args, err := json.Marshal(seg.Tool.Function.Arguments)
			if err != nil {
				panic(err)
			}
			canonical, err := canonicalJSON(string(args))
			if err != nil {
				panic(err)
			}
			o.ToolCalls = append(o.ToolCalls, Call{Name: seg.Tool.Function.Name, Arguments: canonical})
		}
	}
	return o
}

// kinds returns the kinds of output items a client should see, in order:
// consecutive text or thinking segments form one item, and each tool call is
// its own item.
func (s Scenario) kinds() []Kind {
	var kinds []Kind
	for i, seg := range s.Segments {
		if i > 0 && seg.Kind != ToolCall && s.Segments[i-1].Kind == seg.Kind {
			continue
		}
		kinds = append(kinds, seg.Kind)
	}
	return kinds
}

// Builder makes scenario segments with distinct contents, so that output
// assembled from the wrong parts, or in the wrong order, does not match.
type Builder struct {
	texts, thoughts, calls int
}

// Text returns a text segment streamed in two chunks.
func (b *Builder) Text() Segment {
	b.texts++
	return Segment{Kind: Text, Parts: []string{fmt.Sprintf("text %d, ", b.texts), "part 2. "}}
}

// Thinking returns a thinking segment streamed in two chunks.
func (b *Builder) Thinking() Segment {
	b.thoughts++
	return Segment{Kind: Thinking, Parts: []string{fmt.Sprintf("thought %d, ", b.thoughts), "part 2. "}}
}

// ToolCall returns a tool call segment. Calls alternate between the get_weather
// and get_time tools of the scenario requests, and carry the call index a
// model output parser assigns.
func (b *Builder) ToolCall() Segment {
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
	return Segment{Kind: ToolCall, Tool: api.ToolCall{
		ID:       fmt.Sprintf("call_%d", b.calls),
		Function: api.ToolCallFunction{Index: index, Name: name, Arguments: args},
	}}
}

// New returns a scenario whose segments have the given kinds, in order.
func New(name string, ending Ending, kinds ...Kind) Scenario {
	var b Builder
	s := Scenario{Name: name, Ending: ending}
	for _, k := range kinds {
		switch k {
		case Text:
			s.Segments = append(s.Segments, b.Text())
		case Thinking:
			s.Segments = append(s.Segments, b.Thinking())
		case ToolCall:
			s.Segments = append(s.Segments, b.ToolCall())
		}
	}
	return s
}

// Named returns hand-picked scenarios, most of them sequences that have broken
// one of the converters before.
func Named() []Scenario {
	return []Scenario{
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

// Generate returns a scenario for every sequence of one to maxSegments
// segments, with each ending, and again with [Merged] chunking where that
// shares a chunk between segments. A sequence never repeats text or thinking
// back to back, since that is one longer segment, but may repeat tool calls.
func Generate(maxSegments int) []Scenario {
	var sequences [][]Kind
	var extend func(seq []Kind)
	extend = func(seq []Kind) {
		if len(seq) > 0 {
			sequences = append(sequences, seq)
		}
		if len(seq) == maxSegments {
			return
		}
		for _, k := range []Kind{Text, Thinking, ToolCall} {
			if len(seq) > 0 && k != ToolCall && seq[len(seq)-1] == k {
				continue
			}
			extend(append(append([]Kind(nil), seq...), k))
		}
	}
	extend(nil)

	var scenarios []Scenario
	for _, seq := range sequences {
		names := make([]string, len(seq))
		for i, k := range seq {
			names[i] = k.String()
		}
		for _, ending := range []Ending{Stop, Length, Error} {
			name := "gen_" + strings.Join(names, "_") + "_" + ending.String()
			s := New(name, ending, seq...)
			scenarios = append(scenarios, s)
			if s.merges() {
				s.Name += "_merged"
				scenarios = append(scenarios, merged(s))
			}
		}
	}
	return scenarios
}

// Scenarios returns the named scenarios and every generated sequence of up to
// four segments.
func Scenarios() []Scenario {
	return append(Named(), Generate(4)...)
}
