package parsers

import (
	"errors"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// Keep byte offsets into the original response. A second, same-length view
// hides parameter values from header, fence and wrapper detection.
type glimmerSpan struct{ start, end int }
type glimmerRecipient struct {
	glimmerSpan
	name string
}

type glimmerArgument struct{ key, value string }
type glimmerInvocation struct {
	glimmerSpan
	name              string
	invalid, nameless bool
	args              []glimmerArgument
}

type glimmerMarker struct {
	glimmerSpan
	wrapper, nested bool
}

type glimmerTurn struct {
	raw, visible string
	markers      []glimmerMarker
	invokes      []glimmerInvocation
	headers      []glimmerRecipient
}

func glimmerTag(s, kind string) bool {
	if !strings.HasPrefix(s, kind) {
		return false
	}
	r, _ := utf8.DecodeRuneInString(s[len(kind):])
	return r != '_' && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func glimmerScanTurn(s string) *glimmerTurn {
	t := &glimmerTurn{raw: s, visible: s}
	var mask []byte
	var stack []int
	active, last := -1, 0
	for pos := 0; pos < len(s); {
		i := strings.IndexByte(s[pos:], '<')
		if i < 0 {
			break
		}
		i += pos
		pos = i + 1
		tail := s[i:]
		switch {
		case active >= 0 && glimmerTag(tail, glimmerParam):
			key, n, _ := glimmerOpen(tail, glimmerParam)
			if n == 0 {
				continue
			}
			cut, end := glimmerParamClose(tail, n, true)
			if cut < 0 {
				cut = len(tail)
				end = cut
			}
			if mask == nil {
				mask = []byte(s)
			}
			for j := i + n; j < i+cut; j++ {
				mask[j] = ' '
			}
			v := &t.invokes[active]
			v.invalid = v.invalid || i < last || glimmerTrim(s[last:i]) != ""
			v.args = append(v.args, glimmerArgument{key, tail[n:cut]})
			pos = i + end
			last = pos
		case glimmerTag(tail, glimmerInvoke):
			if active >= 0 {
				t.invokes[active].invalid = true
			}
			name, n, _ := glimmerOpen(tail, glimmerInvoke)
			active = len(t.invokes)
			t.invokes = append(t.invokes, glimmerInvocation{glimmerSpan: glimmerSpan{start: i}, name: name, nameless: n == 0})
			last = i + max(n, len(glimmerInvoke))
			t.markers = append(t.markers, glimmerMarker{glimmerSpan: glimmerSpan{start: i}})
		case active >= 0 && strings.HasPrefix(tail, glimmerInvokeEnd):
			v := &t.invokes[active]
			v.invalid = v.invalid || i < last || glimmerTrim(s[last:i]) != ""
			v.end = i + len(glimmerInvokeEnd)
			t.markers[len(t.markers)-1].end = v.end
			active = -1
		case strings.HasPrefix(tail, glimmerATEMCallsOpen):
			if len(stack) > 0 {
				t.markers[stack[len(stack)-1]].nested = true
			}
			stack = append(stack, len(t.markers))
			t.markers = append(t.markers, glimmerMarker{glimmerSpan: glimmerSpan{start: i}, wrapper: true})
		case strings.HasPrefix(tail, glimmerATEMCallsClose):
			if len(stack) > 0 {
				t.markers[stack[len(stack)-1]].end = i + len(glimmerATEMCallsClose)
				stack = stack[:len(stack)-1]
			}
			active = -1
		}
	}
	if mask != nil {
		t.visible = string(mask)
	}
	var fence glimmerFence
	for i := 0; i < len(s); {
		name, size, _ := glimmerHeader(t.visible[i:], i > 0 && glimmerWord(t.visible[i-1]))
		if size == 0 {
			fence.scan(t.visible[i:], true)
			_, w := utf8.DecodeRuneInString(t.visible[i:])
			i += w
			continue
		}
		ok := fence.marker == 0
		if count := len(t.headers); count > 0 && ok {
			before := strings.TrimRightFunc(t.visible[t.headers[count-1].end:i], glimmerSpace)
			ok = strings.HasSuffix(before, glimmerEndMessageTag) || strings.HasSuffix(before, glimmerEndTurnTag)
		}
		if ok {
			t.headers = append(t.headers, glimmerRecipient{glimmerSpan{i, i + size}, name})
			fence.indent = 0
		} else {
			fence.span(t.visible, i, i+size)
		}
		i += size
	}
	return t
}

// bodySpans visits unchanged byte intervals between unquoted controls.
// Both buffered extraction and request-stop matching use these same spans.
func (t *glimmerTurn) bodySpans(start, end int, visit func(int, int)) {
	var f glimmerFence
	s := t.visible[start:end]
	cursor := 0
	for i := 0; i < len(s); {
		if _, size, _ := glimmerHeader(s[i:], i > 0 && glimmerWord(s[i-1])); size > 0 {
			f.span(s, i, i+size)
			i += size
			continue
		}
		if s[i] == '<' && f.marker == 0 {
			n := 0
			for _, m := range glimmerControls {
				if strings.HasPrefix(s[i:], m) {
					n = len(m)
					break
				}
			}
			if n > 0 {
				visit(start+cursor, start+i)
				i += n
				cursor = i
				f.indent = 4
				continue
			}
		}
		f.scan(s[i:], true)
		_, w := utf8.DecodeRuneInString(s[i:])
		i += w
	}
	visit(start+cursor, end)
}

func (t *glimmerTurn) bodies(visit func(self bool, start, end int)) {
	first := len(t.raw)
	if len(t.headers) > 0 {
		first = t.headers[0].start
	}
	if first > 0 {
		visit(false, 0, first)
	}
	for i, h := range t.headers {
		end := len(t.raw)
		if i+1 < len(t.headers) {
			end = t.headers[i+1].start
		}
		trim := strings.TrimRightFunc(t.raw[h.end:end], glimmerSpace)
		for _, m := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
			if strings.HasSuffix(trim, m) {
				end = h.end + len(trim) - len(m)
				break
			}
		}
		visit(h.name == "self", h.end, end)
	}
}

func (t *glimmerTurn) split() (string, string) {
	var visible, thought []string
	t.bodies(func(self bool, start, end int) {
		var out strings.Builder
		t.bodySpans(start, end, func(a, b int) { out.WriteString(t.raw[a:b]) })
		text := out.String()
		if glimmerTrim(text) == "" {
			return
		}
		if self {
			thought = append(thought, text)
		} else {
			visible = append(visible, glimmerTrim(text))
		}
	})
	return strings.Join(visible, "\n\n"), strings.Join(thought, "\n")
}

type glimmerBlock struct {
	glimmerMarker
	cut int
}

// A wrapper immediately after a non-reserved header belongs to it. Otherwise
// only a fresh line outside prose recipients and fences may start a call.
func (t *glimmerTurn) blocks() []glimmerBlock {
	var blocks []glimmerBlock
	var header *glimmerRecipient
	var fence glimmerFence
	next, scanned, skip, offset := 0, 0, 0, 0
	lineText, headerText := false, false
	for _, m := range t.markers {
		if m.start < offset {
			continue
		}
		prefix := t.visible[scanned:m.start]
		if j := strings.LastIndexByte(prefix, '\n'); j >= 0 {
			lineText = false
			prefix = prefix[j+1:]
		}
		lineText = lineText || glimmerTrim(prefix) != ""
		for next < len(t.headers) && t.headers[next].end <= m.start {
			header = &t.headers[next]
			scanned = header.end
			next++
			headerText = false
			fence = glimmerFence{}
		}
		headerText = headerText || glimmerTrim(t.visible[scanned:m.start]) != ""
		for i := scanned; i < m.start; {
			if strings.HasPrefix(t.visible[i:], glimmerEndMessageTag) || strings.HasPrefix(t.visible[i:], glimmerEndTurnTag) {
				if fence.marker == 0 {
					// An excluded wrapper owns its children only for this
					// message. A fresh line after a real end can start a
					// headerless call, even if the example never closed.
					header = nil
					skip = 0
				}
				i += len(glimmerEndMessageTag)
				continue
			}
			fence.scan(t.visible[i:], true)
			i++
		}
		scanned = m.start
		if m.start < skip {
			continue
		}
		if header != nil && header.start < offset {
			header = nil
		}
		adjacent := header != nil && !headerText
		reserved := header != nil && (header.name == "self" || header.name == "user" || header.name == "commentary")
		if fence.marker != 0 || reserved || !adjacent && lineText {
			if m.wrapper {
				skip = m.end
				if skip == 0 {
					skip = len(t.raw)
				}
				if next < len(t.headers) {
					skip = min(skip, t.headers[next].start)
				}
			}
			continue
		}
		cut := m.start
		if adjacent {
			cut = header.start
		}
		blocks = append(blocks, glimmerBlock{m, cut})
		if m.end == 0 {
			break
		}
		offset = m.end
		scanned = offset
		fence = glimmerFence{}
		header = nil
		lineText = false
		headerText = false
	}
	return blocks
}

func glimmerResolveToolName(tools map[string]api.Tool, name string) (string, bool) {
	if _, ok := tools[name]; ok {
		return name, true
	}
	if ns, bare, ok := strings.Cut(name, "."); ok && ns == bare {
		if _, ok := tools[bare]; ok {
			return bare, true
		}
	}
	return name, false
}

// Validate every eligible invocation before returning any call. A length cutoff
// discards the entire call set, including complete calls before the cutoff.
func (t *glimmerTurn) parse(tools []api.Tool, schemas *glimmerSchemas, truncated bool) (string, []api.ToolCall, bool, error) {
	var calls []api.ToolCall
	var normal strings.Builder
	declared := make(map[string]api.Tool, len(tools))
	for _, tool := range tools {
		if tool.Function.Name != "" {
			declared[tool.Function.Name] = tool
		}
	}
	pos, idx := 0, 0
	for _, b := range t.blocks() {
		normal.WriteString(t.raw[pos:b.cut])
		if b.end == 0 {
			if truncated {
				return glimmerTrim(normal.String()), nil, true, nil
			}
			return "", nil, false, errors.New("Incomplete ATEM tool call")
		}
		if b.nested {
			return "", nil, false, errors.New("Nested ATEM call wrappers are malformed")
		}
		pos = b.end
		tail := strings.TrimLeftFunc(t.raw[pos:], glimmerSpace)
		if strings.HasPrefix(tail, glimmerEndMessageTag) || strings.HasPrefix(tail, glimmerEndTurnTag) {
			pos = len(t.raw) - len(tail) + len(glimmerEndMessageTag)
		}
		for idx < len(t.invokes) && t.invokes[idx].start < b.start {
			idx++
		}
		if idx == len(t.invokes) || t.invokes[idx].start >= b.end {
			return "", nil, false, errors.New("Closed ATEM block has no complete invocation")
		}
		cursor := b.start
		for ; idx < len(t.invokes) && t.invokes[idx].start < b.end; idx++ {
			v := t.invokes[idx]
			if v.invalid || v.end == 0 || strings.Contains(strings.ReplaceAll(t.raw[cursor:v.start], glimmerATEMCallsOpen, ""), "atem:") {
				return "", nil, false, errors.New("Malformed invocation in closed ATEM block")
			}
			cursor = v.end
			name, ok := glimmerResolveToolName(declared, v.name)
			if v.nameless {
				return "", nil, false, errors.New("Model called undefined tool None")
			}
			if !ok {
				return "", nil, false, fmt.Errorf("Model called undefined tool %s", glimmerRepr(v.name))
			}
			args, err := schemas.arguments(declared[name].Function, v.args)
			if err != nil {
				return "", nil, false, err
			}
			calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{Name: name, Index: len(calls), Arguments: args}})
		}
		if strings.Contains(strings.ReplaceAll(t.raw[cursor:b.end], glimmerATEMCallsClose, ""), "atem:") {
			return "", nil, false, errors.New("Malformed invocation in closed ATEM block")
		}
	}
	if len(calls) == 0 {
		return t.raw, nil, false, nil
	}
	normal.WriteString(t.raw[pos:])
	return glimmerTrim(normal.String()), calls, false, nil
}
