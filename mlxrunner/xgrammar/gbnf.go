package xgrammar

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/gbnf"
)

// A regex can introduce a NUL after its JSON string has been decoded. Only
// inspect schema regex positions so literal escapes in descriptions and enums
// keep their usual meaning.
func hasNULRegex(tag string) bool {
	if !strings.Contains(tag, `\\0`) && !strings.Contains(tag, `\\x00`) &&
		!strings.Contains(tag, `\\u0000`) && !strings.Contains(tag, `\\U00000000`) &&
		!strings.Contains(tag, `\\u{0`) {
		return false
	}
	type tagFormat struct {
		Schema   any         `json:"json_schema"`
		Content  *tagFormat  `json:"content"`
		Elements []tagFormat `json:"elements"`
		Tags     []tagFormat `json:"tags"`
	}
	var root struct {
		Format tagFormat `json:"format"`
	}
	if json.Unmarshal([]byte(tag), &root) != nil {
		return false // The structural-tag parser reports invalid input.
	}
	var walk func(tagFormat) bool
	walk = func(node tagFormat) bool {
		return schemaHasNULRegex(node.Schema) ||
			node.Content != nil && walk(*node.Content) ||
			slices.ContainsFunc(node.Elements, walk) || slices.ContainsFunc(node.Tags, walk)
	}
	return walk(root.Format)
}

func schemaHasNULRegex(value any) bool {
	switch value := value.(type) {
	case map[string]any:
		if pattern, ok := value["pattern"].(string); ok && regexNUL(pattern) {
			return true
		}
		for key, item := range value {
			switch key {
			case "patternProperties", "properties", "$defs", "definitions", "dependentSchemas":
				if props, ok := item.(map[string]any); ok {
					for name, schema := range props {
						if key == "patternProperties" && regexNUL(name) || schemaHasNULRegex(schema) {
							return true
						}
					}
				}
			case "allOf", "anyOf", "oneOf", "prefixItems", "items", "additionalProperties",
				"contains", "if", "then", "else", "not", "propertyNames", "unevaluatedProperties", "unevaluatedItems":
				if schemaHasNULRegex(item) {
					return true
				}
			}
		}
	case []any:
		return slices.ContainsFunc(value, schemaHasNULRegex)
	}
	return false
}

func regexNUL(pattern string) bool {
	for i := 0; i+1 < len(pattern); i++ {
		if pattern[i] != '\\' {
			continue
		}
		escape := pattern[i+1:]
		switch {
		case strings.HasPrefix(escape, "0"), strings.HasPrefix(escape, "x00"),
			strings.HasPrefix(escape, "u0000"), strings.HasPrefix(escape, "U00000000"):
			return true
		case strings.HasPrefix(escape, "u{"):
			digits, _, ok := strings.Cut(escape[2:], "}")
			if ok && digits != "" && strings.Trim(digits, "0") == "" {
				return true
			}
		}
		i++
	}
	return false
}

// toGBNF lowers the normalized rules emitted for tool structural tags.
// Native dispatch scans for its first complete marker. A plain grammar can
// express the same scan by keeping the longest possible partial marker.
func toGBNF(source string, limit int) (string, error) {
	var out strings.Builder
	var name, body string
	writeRule := func() error {
		if name == "" {
			return nil
		}
		if strings.HasPrefix(body, "TagDispatch(") {
			return writeDispatch(&out, name, body)
		}
		rule, err := plainRule(body)
		if err != nil {
			return err
		}
		fmt.Fprintf(&out, "%s ::= %s\n", name, rule)
		return nil
	}
	for line := range strings.Lines(source) {
		if lhs, rhs, ok := strings.Cut(line, " ::= "); ok && ruleName(lhs) {
			if err := writeRule(); err != nil {
				return "", err
			}
			if out.Len() > limit {
				return "", errors.New("tool grammar exceeds the size limit")
			}
			name, body = lhs, rhs
		} else {
			body += line
		}
	}
	if err := writeRule(); err != nil {
		return "", err
	}
	if out.Len() == 0 || out.Len() > limit {
		return "", errors.New("invalid tool grammar size")
	}
	return out.String(), nil
}

// The native compactor gives rule references short, portable names.
func ruleName(name string) bool {
	if name == "root" {
		return true
	}
	if len(name) < 2 || name[0] != 'r' {
		return false
	}
	for _, digit := range name[1:] {
		if digit < '0' || digit > '9' {
			return false
		}
	}
	return true
}

var grammarEscapes = strings.NewReplacer(
	`\0`, `\x00`, `\a`, `\x07`, `\b`, `\x08`, `\v`, `\x0B`,
	`\f`, `\x0C`, `\e`, `\x1B`, `\?`, `?`, `\'`, `'`,
	`\/`, `/`, `\\`, `\\`, `\"`, `\"`, `\]`, `\x5D`, `\-`, `\x2D`,
)

func literalEnd(text string, end byte) int {
	for i := 1; i < len(text); i++ {
		if text[i] == end {
			return i + 1
		}
		if text[i] == '\\' {
			i++
		}
	}
	return 0
}

func plainRule(body string) (string, error) {
	var out strings.Builder
	for i := 0; i < len(body); {
		switch body[i] {
		case '"', '[':
			end := body[i]
			if end == '[' {
				end = ']'
			}
			n := literalEnd(body[i:], end)
			if n == 0 {
				return "", errors.New("unterminated tool grammar literal")
			}
			out.WriteString(grammarEscapes.Replace(body[i : i+n]))
			i += n
		case '{':
			repeat, _, ok := strings.Cut(body[i:], "}")
			if !ok {
				return "", errors.New("unterminated tool grammar repetition")
			}
			// XGrammar prints -1 as the upper bound for an open repeat.
			out.WriteString(strings.TrimSuffix(repeat, " -1"))
			out.WriteByte('}')
			i += len(repeat) + 1
		case '(':
			if strings.HasPrefix(body[i:], "(=") {
				// The schema converter's string and object-key helpers
				// annotate the following whitespace and delimiter. Those
				// delimiters are already consumed by their parent rules.
				if !strings.HasSuffix(strings.TrimSpace(body[i:]), ` [,}\]:]))`) {
					return "", errors.New("unsupported tool grammar lookahead")
				}
				return strings.TrimSpace(out.String()), nil
			}
			out.WriteByte(body[i])
			i++
		case ')', '*', '+', '?', '|', ' ', '\t', '\n':
			out.WriteByte(body[i])
			i++
		default:
			word, _, _ := strings.Cut(body[i:], " ")
			n := strings.IndexAny(word, "(){}[]\"|*+?\t\n")
			if n < 0 {
				n = len(word)
			}
			if !ruleName(word[:n]) {
				return "", errors.New("unsupported tool grammar rule")
			}
			out.WriteString(word[:n])
			i += n
		}
	}
	return strings.TrimSpace(out.String()), nil
}

func writeDispatch(out *strings.Builder, name, body string) error {
	// Native output lists each dispatch target on its own line, followed
	// by the loop policy and the excluded markers.
	lines := strings.Split(strings.TrimSpace(body), "\n")
	if len(lines) < 4 || lines[0] != "TagDispatch(" || lines[len(lines)-1] != ")" {
		return errors.New("invalid tool grammar dispatch")
	}
	loop := strings.TrimSpace(lines[len(lines)-3])
	if loop != "loop_after_dispatch=true," && loop != "loop_after_dispatch=false," {
		return errors.New("invalid tool grammar dispatch loop")
	}
	targets := map[string]string{}
	for _, line := range lines[1 : len(lines)-3] {
		entry := strings.TrimSpace(line)
		if !strings.HasPrefix(entry, "(\"") || !strings.HasSuffix(entry, "),") {
			return errors.New("invalid tool grammar dispatch entry")
		}
		n := literalEnd(entry[1:], '"')
		if n == 0 {
			return errors.New("invalid tool grammar dispatch marker")
		}
		marker, err := strconv.Unquote(entry[1 : 1+n])
		rule, ok := strings.CutPrefix(entry[1+n:len(entry)-2], ", ")
		if err != nil || !ok || !ruleName(rule) || marker == "" || targets[marker] != "" {
			return errors.New("invalid tool grammar dispatch entry")
		}
		if loop == "loop_after_dispatch=true," {
			rule += " " + name
		}
		targets[marker] = rule
	}

	excludes, ok := strings.CutPrefix(strings.TrimSpace(lines[len(lines)-2]), "excludes=(")
	if !ok || !strings.HasSuffix(excludes, ")") {
		return errors.New("invalid tool grammar dispatch exclusions")
	}
	for excludes = strings.TrimSuffix(excludes, ")"); excludes != ""; {
		n := literalEnd(excludes, '"')
		if excludes[0] != '"' || n == 0 {
			return errors.New("invalid tool grammar dispatch exclusion")
		}
		marker, err := strconv.Unquote(excludes[:n])
		if err != nil || marker == "" || targets[marker] != "" {
			return errors.New("invalid tool grammar dispatch exclusion")
		}
		targets[marker] = ""
		excludes = excludes[n:]
		if excludes != "" {
			excludes, ok = strings.CutPrefix(excludes, ", ")
			if !ok {
				return errors.New("invalid tool grammar dispatch exclusion list")
			}
		}
	}

	return writeDispatchRules(out, name, targets, true)
}

// TextBeforeMarkersGBNF emits a text rule that ends before any complete marker.
// Other text, including incomplete markers at the end of the response, is legal.
func TextBeforeMarkersGBNF(name string, markers ...string) (string, error) {
	targets := make(map[string]string, len(markers))
	for _, marker := range markers {
		if marker != "" {
			targets[marker] = ""
		}
	}
	var out strings.Builder
	if err := writeDispatchRules(&out, name, targets, true); err != nil {
		return "", err
	}
	return out.String(), nil
}

// TextThroughMarkerGBNF consumes text up to and including the closing marker.
// A complete excluded marker cannot appear in that text.
func TextThroughMarkerGBNF(name, close, exclude string) (string, error) {
	var out strings.Builder
	if err := writeDispatchRules(&out, name, map[string]string{close: `""`, exclude: ""}, false); err != nil {
		return "", err
	}
	return out.String(), nil
}

func writeDispatchRules(out *strings.Builder, name string, targets map[string]string, optionalEnd bool) error {
	markers := make([]string, 0, len(targets))
	for marker := range targets {
		markers = append(markers, marker)
	}
	slices.SortFunc(markers, func(a, b string) int {
		if len(a) != len(b) {
			return len(b) - len(a)
		}
		return strings.Compare(a, b)
	})
	for _, marker := range markers {
		for _, b := range []byte(marker) {
			if b > 0x7e || b < 0x20 && b != '\t' && b != '\n' && b != '\r' {
				return errors.New("tool grammar dispatch requires ASCII markers")
			}
		}
	}
	scan := gbnf.NewMarkerScan(markers)
	states := make([]string, scan.States())
	states[0] = name
	for i := 1; i < len(states); i++ {
		states[i] = fmt.Sprintf("%s-d%d", name, i)
	}
	for state, stateName := range states {
		groups := map[string][]byte{}
		var order []string
		var special []byte
		for _, r := range scan.Alphabet() {
			next, marker := scan.Next(state, r)
			rule := states[next]
			if marker >= 0 {
				rule = targets[markers[marker]]
			}
			if rule == name {
				continue
			}
			b := byte(r)
			special = append(special, b)
			if rule == "" {
				continue
			}
			if len(groups[rule]) == 0 {
				order = append(order, rule)
			}
			groups[rule] = append(groups[rule], b)
		}

		fmt.Fprintf(out, "%s ::= ", stateName)
		// Every character outside special resets the scan. At the root,
		// consume a whole run of those characters without recursing.
		if len(special) == 0 && state == 0 {
			out.WriteString("[\\x00-\\U0010ffff]*\n")
			continue
		}
		other := dispatchClass(special, true)
		if state == 0 {
			fmt.Fprintf(out, "%s* (", other)
		}
		var alternatives []string
		if optionalEnd {
			alternatives = append(alternatives, `""`)
		}
		if state != 0 {
			alternatives = append(alternatives, other+" "+name)
		}
		for _, rule := range order {
			alternatives = append(alternatives, dispatchClass(groups[rule], false)+" "+rule)
		}
		out.WriteString(strings.Join(alternatives, " | "))
		if state == 0 {
			out.WriteByte(')')
		}
		out.WriteByte('\n')
	}
	return nil
}

func dispatchClass(chars []byte, negate bool) string {
	if len(chars) == 0 && negate {
		return `[\x00-\U0010ffff]`
	}
	var out strings.Builder
	out.WriteByte('[')
	if negate {
		out.WriteByte('^')
	}
	for _, b := range chars {
		if b < 0x20 || strings.ContainsRune(`[\]^-"`, rune(b)) {
			fmt.Fprintf(&out, "\\x%02X", b)
		} else {
			out.WriteByte(b)
		}
	}
	out.WriteByte(']')
	return out.String()
}
