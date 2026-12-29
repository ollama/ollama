package parsers

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	glimmerCallsOpen   = "<atem:function_calls>"
	glimmerCallsClose  = "</atem:function_calls>"
	glimmerInvokeOpen  = `<atem:invoke name="`
	glimmerInvokeClose = "</atem:invoke>"
	glimmerParamOpen   = `<atem:parameter name="`
	glimmerParamClose  = "</atem:parameter>"
)

// glimmerNest is the opening tags of calls that aren't closed yet. Arguments and
// text can have calls too.
type glimmerNest []string

func (n glimmerNest) has(tag string) bool {
	return slices.Contains(n, tag)
}

// follow adds an opening tag, or takes out the one that a tag closes, with what's
// open in that. It reports whether after, the text behind it, needs to go on.
func (n *glimmerNest) follow(tag, after string, done bool) (wait bool) {
	switch tag {
	case glimmerCallsClose:
		n.close(glimmerCallsOpen)
	case glimmerInvokeClose:
		n.close(glimmerInvokeOpen)
	case glimmerParamClose:
		n.close(glimmerParamOpen)
	case glimmerInvokeOpen, glimmerParamOpen:
		name, _, wait := glimmerAttribute(after, done)
		if name == "" {
			return wait
		}
		fallthrough
	case glimmerCallsOpen:
		if len(*n) < 1000 {
			*n = append(*n, tag)
		}
	}
	return false
}

func (n *glimmerNest) close(tag string) bool {
	for i, open := range slices.Backward(*n) {
		if open == tag {
			*n = (*n)[:i]
			return true
		}
	}
	return false
}

// readCall reads a tool call once all of it is here:
//
//	<atem:function_calls>
//	<atem:invoke name="NAME">
//	<atem:parameter name="KEY">VALUE</atem:parameter>
//	</atem:invoke>
//	</atem:function_calls>
//
// A value isn't escaped, so it can have the same tags, or whole messages.
func (p *GlimmerParser) readCall(text string, done bool) (bool, error) {
	for {
		i := strings.IndexByte(text[p.pos:], '<')
		if i < 0 {
			p.pos = len(text)
			break
		}
		p.pos += i
		rest := text[p.pos:]
		tag, wait := glimmerTag(rest, done, glimmerEndMessageTag, glimmerEndTurnTag, glimmerCallsOpen, glimmerCallsClose,
			glimmerInvokeOpen, glimmerInvokeClose, glimmerParamOpen, glimmerParamClose)
		if wait {
			break
		}
		switch tag {
		default:
			if p.nest.follow(tag, rest[len(tag):], done) {
				return false, nil
			}
		case glimmerEndMessageTag, glimmerEndTurnTag:
			_, n, partial := glimmerHeader(strings.TrimLeft(rest[len(tag):], glimmerSpace), false)
			if partial && !done {
				return false, nil
			}
			// Some values look like the end of the call again and again.
			if n == 0 && !partial || len(p.nest) > 0 || p.tries == 20 {
				break
			}
			readings := []glimmerReading{glimmerNested, glimmerMessages}
			if strings.HasSuffix(strings.TrimRight(text[:p.pos], glimmerSpace), glimmerCallsClose) {
				readings = append(readings, glimmerGuess)
			}
			if _, err := p.parseCalls(text[:p.pos], readings...); err == nil {
				return true, nil
			}
			p.tries++
			p.nest = glimmerNest{glimmerCallsOpen, glimmerInvokeOpen, glimmerParamOpen}
		}
		p.pos += max(1, len(tag))
	}
	if !done {
		return false, nil
	}
	return p.finishCall(text)
}

// finishCall reads a call that's over, even if it isn't clear where a parameter
// ends. It doesn't take what the model wrote after giving up on the call. But if
// the response was cut off, the call may not be over.
func (p *GlimmerParser) finishCall(text string) (bool, error) {
	readings := []glimmerReading{glimmerNested, glimmerMessages}
	if p.cutOff {
		readings = readings[:1]
	}
	whole, err := p.parseCalls(text, readings...)
	if err != nil && !p.cutOff {
		end := glimmerMessageEnd(text)
		whole, err = p.parseCalls(text[:end], glimmerGuess)
		if err != nil {
			if _, failed := p.parseCalls(text[:end], glimmerRepair); failed == nil {
				err = nil
			}
		}
	}
	if err == nil {
		return true, nil
	}
	p.calls = append(p.calls, whole...)
	closed := len(p.nest) == 0 && strings.HasSuffix(strings.TrimRight(text, glimmerSpace), glimmerCallsClose)
	if p.cutOff && (!closed || errors.Is(err, errGlimmerUnfinished)) {
		p.used, p.pos, err = p.used+len(text), 0, nil
	}
	return false, err
}

// glimmerMessageEnd returns where the first message in s ends.
func glimmerMessageEnd(s string) int {
	for i := 0; ; i++ {
		next := strings.IndexByte(s[i:], '<')
		if next < 0 {
			return len(s)
		}
		i += next
		if tag, _ := glimmerTag(s[i:], true, glimmerEndMessageTag, glimmerEndTurnTag); tag != "" {
			if _, n, _ := glimmerHeader(strings.TrimLeft(s[i+len(tag):], glimmerSpace), false); n > 0 {
				return i
			}
		}
	}
}

// glimmerReading is a way to tell where a value ends that quotes calls.
type glimmerReading int

const (
	glimmerNested   glimmerReading = iota // every call that it quotes ends
	glimmerMessages                       // a quoted message can end inside a call
	glimmerGuess                          // some other call doesn't end
	glimmerRepair                         // a tool without parameters got half of one
)

// parseCalls reads the calls at the start of s, in the first way that works.
// There's normally one to a message, but like Meta's server this takes several,
// or one without a <atem:function_calls>. If it fails, it returns the calls that
// are followed by another tag.
func (p *GlimmerParser) parseCalls(s string, readings ...glimmerReading) (whole []api.ToolCall, err error) {
	for _, reading := range readings {
		if whole, err = p.parseCallsAs(s, reading); err == nil {
			break
		}
	}
	return whole, err
}

func (p *GlimmerParser) parseCallsAs(s string, reading glimmerReading) (whole []api.ToolCall, err error) {
	var calls []api.ToolCall
	rest, open := s, 0
	for {
		rest = strings.TrimLeft(rest, glimmerSpace)
		tag, _ := glimmerTag(rest, true, glimmerCallsOpen, glimmerCallsClose, glimmerInvokeOpen)
		// Another call can be cut off in its first tag.
		if _, partial := glimmerTag(rest, false, glimmerCallsOpen, glimmerInvokeOpen); tag != "" || partial && len(rest) > 1 {
			whole = calls
		}
		if tag == "" {
			break
		}
		rest = rest[len(tag):]
		switch tag {
		case glimmerCallsOpen:
			open++
		case glimmerCallsClose:
			open--
		default:
			call, after, err := p.parseCall(rest, reading)
			if err != nil {
				return whole, fmt.Errorf("parse Glimmer call to %q: %w", call.Function.Name, err)
			}
			call.Function.Index = p.callIndex + len(calls)
			calls = append(calls, call)
			rest = after
		}
	}
	if len(calls) == 0 || open > 0 {
		return whole, errors.New("parse Glimmer call: unfinished " + glimmerCallsOpen)
	}
	if reading == glimmerRepair && !glimmerCallEnds(rest) {
		return whole, errors.New("parse Glimmer call: text after half a parameter")
	}

	p.calls = append(p.calls, calls...)
	p.callIndex += len(calls)
	p.inCall = false
	p.started = false // another header can follow, even without an end tag
	p.used += len(s) - len(rest)
	p.pos = 0
	return nil, nil
}

var errGlimmerUnfinished = errors.New("unfinished parameter")

func (p *GlimmerParser) parseCall(s string, reading glimmerReading) (call api.ToolCall, rest string, err error) {
	name, rest := glimmerCallName(s)
	if name == "" {
		return call, "", errors.New("missing name")
	}
	call.Function.Name = p.toolName(name)
	call.Function.Arguments = api.NewToolCallFunctionArguments()
	tool, declared := p.tools[call.Function.Name]
	schema := newGlimmerSchema(tool)

	if reading == glimmerRepair && declared && schema.takesNone() {
		if after, ok := p.halfParam(rest, call.Function.Name); ok {
			return call, after, nil
		}
	}

	for {
		rest = strings.TrimLeft(rest, glimmerSpace)
		if after, ok := strings.CutPrefix(rest, glimmerInvokeClose); ok {
			return call, after, nil
		}
		attribute, ok := strings.CutPrefix(rest, glimmerParamOpen)
		key, value, _ := glimmerAttribute(attribute, true)
		if !ok || key == "" {
			return call, "", errors.New("expected a parameter or " + glimmerInvokeClose)
		}
		key = glimmerUnescapeAttribute(key, schema.has)
		if _, ok := call.Function.Arguments.Get(key); ok {
			return call, "", fmt.Errorf("repeated parameter %q", key)
		}
		n := glimmerValueLen(value, reading, func(next string) bool {
			next = glimmerUnescapeAttribute(next, schema.has)
			_, used := call.Function.Arguments.Get(next)
			return schema.has(next) && !used && next != key
		})
		if n < 0 {
			return call, "", fmt.Errorf("%w %q", errGlimmerUnfinished, key)
		}
		call.Function.Arguments.Set(key, schema.value(key, glimmerUnescape(value[:n])))
		rest = value[n+len(glimmerParamClose):]
	}
}

// halfParam reads the end of a call that has only a part of a parameter: a closing
// tag, or an opening tag with the name of the tool. The model can write that for a
// tool without parameters. It returns what follows the call.
func (p *GlimmerParser) halfParam(s, tool string) (rest string, ok bool) {
	s = strings.TrimLeft(s, glimmerSpace)
	if after, ok := strings.CutPrefix(s, glimmerParamClose); ok {
		s = after
	} else if after, ok := strings.CutPrefix(s, glimmerParamOpen); ok {
		name, after, _ := glimmerAttribute(after, true)
		if name == "" || p.toolName(name) != tool {
			return "", false
		}
		s = after
	} else {
		return "", false
	}
	return strings.CutPrefix(strings.TrimLeft(s, glimmerSpace), glimmerInvokeClose)
}

// glimmerValueLen returns the length of the value at the start of s, or -1. It
// ends at a closing tag before another parameter or the end of the call, unless
// that belongs to a call that it quotes. In a guess it doesn't have to, if the
// tool expects the next parameter or the message ends there.
func glimmerValueLen(s string, reading glimmerReading, expected func(string) bool) int {
	var nest glimmerNest
	early := -1 // where a call ends that has more text after it
	for i := 0; ; {
		next := strings.IndexByte(s[i:], '<')
		if next < 0 {
			return early
		}
		i += next
		tag, _ := glimmerTag(s[i:], true, glimmerEndMessageTag, glimmerEndTurnTag, glimmerCallsOpen, glimmerCallsClose,
			glimmerInvokeOpen, glimmerInvokeClose, glimmerParamOpen, glimmerParamClose)
		after := strings.TrimLeft(s[i+len(tag):], glimmerSpace)
		switch tag {
		default:
			nest.follow(tag, after, true)
		case glimmerEndMessageTag, glimmerEndTurnTag:
			if _, n, _ := glimmerHeader(after, false); n > 0 && reading != glimmerNested {
				nest = nil
			}
		case glimmerParamClose:
			quoted := nest.close(glimmerParamOpen)
			if next, ok := strings.CutPrefix(after, glimmerParamOpen); ok {
				name, _, _ := glimmerAttribute(next, true)
				if !quoted || reading == glimmerGuess && expected(name) {
					return i
				}
			} else if after, ok := strings.CutPrefix(after, glimmerInvokeClose); ok {
				after = strings.TrimPrefix(strings.TrimLeft(after, glimmerSpace), glimmerCallsClose)
				switch ends := glimmerCallEnds(after); {
				case ends && !quoted:
					return i
				case reading != glimmerGuess:
				case ends:
					// If the call can have ended early, and the text after that
					// has only whole calls, this is the end of one of those.
					nest.close(glimmerInvokeOpen)
					nest.close(glimmerCallsOpen)
					if early >= 0 && len(nest) == 0 {
						return early
					}
					return i
				case !quoted && early < 0:
					early = i
				}
			}
		}
		i += max(1, len(tag))
	}
}

// glimmerCallEnds reports whether s has what can follow a call: nothing, another
// call, or the end of the message.
func glimmerCallEnds(s string) bool {
	s = strings.TrimLeft(s, glimmerSpace)
	tag, partial := glimmerTag(s, false, glimmerEndMessageTag, glimmerEndTurnTag, glimmerAssistant, glimmerCallsOpen, glimmerInvokeOpen)
	switch tag {
	case "":
		return partial // s is empty, or ends inside the tag
	case glimmerEndMessageTag, glimmerEndTurnTag:
		s = strings.TrimLeft(s[len(tag):], glimmerSpace)
	case glimmerCallsOpen, glimmerInvokeOpen:
		return true
	}
	_, n, partial := glimmerHeader(s, false)
	return n > 0 || partial
}

// glimmerAttribute reads the rest of name="...">.
func glimmerAttribute(s string, done bool) (name, rest string, wait bool) {
	i := strings.IndexAny(s, "\"<>\n")
	if i < 0 {
		return "", "", !done && len(s) < 256
	}
	if rest, ok := strings.CutPrefix(s[i:], `">`); ok {
		return s[:i], rest, false
	}
	return "", "", !done && s[i:] == `"`
}

// glimmerCallName reads the rest of a call's name. The model can put the
// <|message|> of a header in it, or in place of the closing quote.
func glimmerCallName(s string) (name, rest string) {
	for {
		i := strings.IndexAny(s, "\"<>\n")
		if i < 0 {
			return "", ""
		}
		name, s = name+s[:i], s[i:]
		if rest, ok := strings.CutPrefix(s, `">`); ok {
			return name, rest
		}
		rest, ok := strings.CutPrefix(s, glimmerMessageTag)
		if !ok {
			return "", ""
		}
		if strings.HasPrefix(rest, glimmerParamOpen) {
			return name, rest
		}
		s = rest
	}
}

// toolName returns the tool that the model means. It often repeats a tool's
// namespace, as in read.read for read. The renderer does too, for a tool named
// user, as often as it takes to tell it from the others.
func (p *GlimmerParser) toolName(name string) string {
	declared := func(name string) bool {
		_, ok := p.tools[name]
		return ok
	}
	name = glimmerUnescapeAttribute(name, declared)
	namespace, base, _ := strings.Cut(name, ".")
	switch {
	case declared(name):
		return name
	case strings.ReplaceAll(name+".", namespace+".", "") == "":
		return namespace
	case strings.HasPrefix(base, namespace+"."):
		return base
	}
	return name
}

var glimmerAttributes = strings.NewReplacer("&amp;", "&", "&quot;", `"`, "&#39;", "'", "&lt;", "<", "&gt;", ">")

// glimmerUnescapeAttribute undoes the renderer's escaping, unless the tool has
// just the name as it is.
func glimmerUnescapeAttribute(name string, known func(string) bool) string {
	if unescaped := glimmerAttributes.Replace(name); known(unescaped) || !known(name) {
		return unescaped
	}
	return name
}

// glimmerSchema is a tool's parameters. The model writes strings as they are and
// anything else as JSON, so the schema says which one a value is.
type glimmerSchema map[string]any

func newGlimmerSchema(tool api.Tool) (schema glimmerSchema) {
	if data, err := json.Marshal(tool.Function.Parameters); err == nil {
		_ = json.Unmarshal(data, &schema)
	}
	return schema
}

// each calls f with schema and every schema it refers to or combines.
func (g glimmerSchema) each(schema any, f func(map[string]any)) {
	seen := make(map[string]bool)
	var visit func(any)
	visit = func(schema any) {
		s, ok := schema.(map[string]any)
		if !ok {
			return
		}
		f(s)
		if ref, ok := s["$ref"].(string); ok && !seen[ref] {
			seen[ref] = true
			var target any = map[string]any(g)
			for _, key := range strings.Split(strings.TrimPrefix(ref, "#/"), "/") {
				fields, _ := target.(map[string]any)
				target = fields[key]
			}
			visit(target)
		}
		for _, key := range []string{"anyOf", "oneOf", "allOf"} {
			options, _ := s[key].([]any)
			for _, option := range options {
				visit(option)
			}
		}
	}
	visit(schema)
}

func (g glimmerSchema) has(key string) (ok bool) {
	g.each(map[string]any(g), func(s map[string]any) {
		properties, _ := s["properties"].(map[string]any)
		_, found := properties[key]
		ok = ok || found
	})
	return ok
}

// takesNone reports whether this is the plain schema of a tool without parameters:
// an object whose properties are given and empty, and no keyword that could ask for one.
func (g glimmerSchema) takesNone() bool {
	for key, value := range g {
		switch key {
		case "type", "properties", "title", "description", "$schema":
		case "additionalProperties":
			if value != false {
				return false
			}
		case "required":
			if names, ok := value.([]any); !ok || len(names) > 0 {
				return false
			}
		default:
			return false
		}
	}
	properties, ok := g["properties"].(map[string]any)
	return ok && len(properties) == 0 && g["type"] == "object"
}

// types returns the JSON types that a parameter can have, if the schema says. If
// raw is one of the strings that the schema lists, it's only a string.
func (g glimmerSchema) types(key, raw string) (types []string) {
	var listed, exact bool
	g.each(map[string]any(g), func(object map[string]any) {
		properties, _ := object["properties"].(map[string]any)
		property, ok := properties[key]
		if !ok {
			property = object["additionalProperties"]
		}
		g.each(property, func(s map[string]any) {
			values, limited := s["enum"].([]any)
			if value, ok := s["const"]; ok {
				values, limited = []any{value}, true
			}
			named, _ := s["type"].([]any)
			if name, ok := s["type"].(string); ok {
				named = []any{name}
			}
			for _, value := range values {
				if text, ok := value.(string); ok {
					listed, exact = true, exact || text == raw
				} else if len(named) == 0 {
					types = append(types, glimmerType(value))
				}
			}
			for _, name := range named {
				if name, ok := name.(string); ok && (name != "string" || !limited) {
					types = append(types, name)
				}
			}
		})
	})
	if exact || listed && len(types) == 0 {
		return []string{"string"}
	}
	return types
}

// glimmerType returns the type of a JSON value.
func glimmerType(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	}
	return "string"
}

var (
	glimmerNumber = regexp.MustCompile(`^([+-]?)0*(\d*)(?:\.(\d*))?([eE][+-]?\d+)?$`)
	glimmerWhole  = regexp.MustCompile(`^(-?\d+)(?:\.0*)?([eE]\+?\d+)?$`)
)

// value reads a parameter the way Meta's server does. A value that doesn't fit
// the schema is returned as is, so that the client can tell the model.
func (g glimmerSchema) value(key, raw string) any {
	types := g.types(key, raw)
	is := func(name string) bool { return slices.Contains(types, name) }
	str, number := is("string"), is("number")
	text := strings.Trim(raw, glimmerSpace)
	switch {
	case str:
	case is("boolean") && (strings.EqualFold(text, "true") || strings.EqualFold(text, "false")):
		text = strings.ToLower(text)
	case number || is("integer"):
		// The model also writes numbers that aren't JSON, like +5, 007, .5 and 5.
		m := glimmerNumber.FindStringSubmatch(text)
		if _, err := strconv.ParseFloat(text, 64); m == nil || err != nil {
			break
		}
		text = strings.TrimPrefix(m[1], "+") + cmp.Or(m[2], "0")
		if m[3] != "" {
			text += "." + m[3]
		}
		text += m[4]
	}
	var v any
	if json.Unmarshal([]byte(text), &v) != nil {
		return raw
	}

	// Meta's server always returns text if a parameter can be a string. But if it
	// can also be a list, the model means one when it writes one.
	t, whole := glimmerType(v), glimmerWhole.FindStringSubmatch(text)
	fits := len(types) == 0 || is(t) || t == "null" && !str ||
		t == "number" && is("integer") && whole != nil && (!str || whole[1] == text)
	if !fits {
		return raw
	}

	switch v := v.(type) {
	case nil:
		return nil
	case string:
		return raw
	case bool:
		return v
	case float64:
		if is("integer") && !number && whole != nil && whole[2] == "" {
			text = whole[1] // without the .0
		}
		if n, err := strconv.Atoi(text); err == nil {
			return n
		}
		if is("integer") && !number && math.Abs(v) < 1<<53 {
			return int(v)
		}
		return json.Number(text)
	default:
		// Keep the order of the fields and the digits of the numbers.
		return json.RawMessage(text)
	}
}
