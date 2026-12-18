package gbnf

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// textBeforeXMLCall leaves the tool tag available as prose until the model
// begins a function header. Whitespace between the two tags is optional.
func textBeforeXMLCall(name, trigger string) (string, error) {
	if err := validateTextMarker(trigger); err != nil {
		return "", err
	}
	marker := trigger + "<function="
	var grammar strings.Builder
	fmt.Fprintf(&grammar, "%s ::= [^<]* (\"\" | \"<\" %s-1)\n", name, name)
	for i := 1; i < len(marker); i++ {
		// At the inner '<', a second tool opener can start. Keep any
		// shorter matching prefix as a transition in the same text scan.
		prefix := marker[:i]
		nextBytes := []byte{'<'}
		for j := 1; j <= i; j++ {
			if strings.HasSuffix(prefix, marker[:j]) && !slices.Contains(nextBytes, marker[j]) {
				nextBytes = append(nextBytes, marker[j])
			}
		}
		excluded := markerClass(nextBytes)
		if i == len(trigger) {
			excluded += ` \t\r\n`
		}
		fmt.Fprintf(&grammar, "%s-%d ::= \"\" | [^%s] %s", name, i, excluded, name)
		if i == len(trigger) {
			fmt.Fprintf(&grammar, " | space-char %s-%d", name, i)
		}
		for _, b := range nextBytes {
			next := min(i+1, len(marker))
			for !strings.HasSuffix(prefix+string(b), marker[:next]) {
				next--
			}
			if next == len(marker) {
				continue
			}
			fmt.Fprintf(&grammar, " | %q %s-%d", string(b), name, next)
		}
		grammar.WriteByte('\n')
	}
	return grammar.String(), nil
}

// recursiveText uses right-recursive prefix rules so an ordinary
// character always returns to the same matcher state. Complete blocked
// markers must be matched by the enclosing rule. A nonempty end is consumed
// here and is required.
func recursiveText(name, end string, markers ...string) (string, error) {
	all := markers
	if end != "" {
		all = slices.Concat(markers, []string{end})
	}
	chars := make(map[byte]struct{})
	for _, marker := range all {
		if err := validateTextMarker(marker); err != nil {
			return "", err
		}
		for i := 1; i < len(marker); i++ {
			chars[marker[i]] = struct{}{}
		}
	}
	alphabet := slices.Sorted(maps.Keys(chars))
	var grammar strings.Builder
	prefix := name + "-lt"
	fmt.Fprintf(&grammar, "%s ::= [^<] %s | \"<\" %s", name, name, prefix)
	if end == "" {
		grammar.WriteString(" | \"\"")
	}
	grammar.WriteByte('\n')
	tails := make([]string, len(markers))
	for i, marker := range markers {
		tails[i] = marker[1:]
	}
	writeRecursiveText(&grammar, name, prefix, prefix, strings.TrimPrefix(end, "<"), end == "", alphabet, tails)
	fmt.Fprintf(&grammar, "%s-safe-char ::= [^<%s] %s\n", name, markerClass(alphabet), name)
	return grammar.String(), nil
}

func writeRecursiveText(grammar *strings.Builder, root, less, state, end string, optional bool, alphabet []byte, tails []string) {
	children := make(map[byte][]string)
	for _, tail := range tails {
		children[tail[0]] = append(children[tail[0]], tail[1:])
	}
	if end != "" {
		if _, ok := children[end[0]]; !ok {
			children[end[0]] = nil
		}
	}
	nextBytes := slices.Sorted(maps.Keys(children))
	// Keep the common mismatch immediately after '<' on a direct transition.
	// Deeper prefixes share a fallback so the compiler builds fewer masks.
	if state == less {
		fmt.Fprintf(grammar, "%s ::= [^<%s] %s", state, markerClass(nextBytes), root)
	} else {
		fmt.Fprintf(grammar, "%s ::= %s-safe-char", state, root)
	}
	fmt.Fprintf(grammar, " | \"<\" %s", less)
	if optional {
		grammar.WriteString(" | \"\"")
	}
	for _, b := range nextBytes {
		if end == string(b) {
			fmt.Fprintf(grammar, " | %q", string(b))
		} else if !slices.Contains(children[b], "") {
			fmt.Fprintf(grammar, " | %q %s-%02x", string(b), state, b)
		}
	}
	if state != less {
		other := slices.DeleteFunc(slices.Clone(alphabet), func(b byte) bool { return slices.Contains(nextBytes, b) })
		if len(other) > 0 {
			fmt.Fprintf(grammar, " | [%s] %s", markerClass(other), root)
		}
	}
	grammar.WriteByte('\n')
	for _, b := range nextBytes {
		if end == string(b) || slices.Contains(children[b], "") {
			continue
		}
		nextEnd := ""
		if end != "" && end[0] == b {
			nextEnd = end[1:]
		}
		writeRecursiveText(grammar, root, less, fmt.Sprintf("%s-%02x", state, b), nextEnd, optional, alphabet, children[b])
	}
}

// toolText matches text split at '<'. Each chunk can end at the next '<' or
// the end of output. It cannot run through a complete marker. The rule after
// this one, if any, must start with '<'. When end is set, this rule consumes it.
func toolText(name, end, invalidCharacters string, markers ...string) (string, error) {
	if end != "" {
		markers = slices.Concat(markers, []string{end})
	}
	var tails []string
	var alphabet []byte
	for _, marker := range markers {
		if err := validateTextMarker(marker); err != nil {
			return "", err
		}
		tail := marker[1:]
		tails = append(tails, tail)
		for i := range len(tail) {
			b := tail[i]
			if !slices.Contains(alphabet, b) {
				alphabet = append(alphabet, b)
			}
		}
	}
	slices.Sort(alphabet)

	var grammar strings.Builder
	run := name + "-run"
	fmt.Fprintf(&grammar, "%s ::= [^<%s]*\n", run, invalidCharacters)
	fmt.Fprintf(&grammar, "%s ::= %s (%q %s-chunk)*", name, run, "<", name)
	if end != "" {
		fmt.Fprintf(&grammar, " %q", end)
	}
	grammar.WriteByte('\n')

	// Sharing this rule lets XGrammar build the large ordinary-text token
	// mask once. At a partial marker only its ASCII alphabet needs a
	// state-specific mask.
	safeTail := name + "-safe-tail"
	fmt.Fprintf(&grammar, "%s ::= [^<%s%s] %s\n", safeTail, markerClass(alphabet), invalidCharacters, run)
	writeChunks(&grammar, name+"-chunk", run, safeTail, alphabet, tails)
	return grammar.String(), nil
}

func validateTextMarker(marker string) error {
	if len(marker) < 2 || marker[0] != '<' || strings.Contains(marker[1:], "<") {
		return fmt.Errorf("invalid tool grammar text marker %q", marker)
	}
	for i := 1; i < len(marker); i++ {
		b := marker[i]
		if b > 0x7e || b < 0x20 && b != '\t' && b != '\n' && b != '\r' {
			return fmt.Errorf("tool grammar requires ASCII markers, got %q", marker)
		}
	}
	return nil
}

func writeChunks(grammar *strings.Builder, name, run, safeTail string, alphabet []byte, tails []string) {
	children := make(map[byte][]string)
	for _, tail := range tails {
		children[tail[0]] = append(children[tail[0]], tail[1:])
	}
	fmt.Fprintf(grammar, "%s ::= \"\" | %s", name, safeTail)
	var different []byte
	for _, b := range alphabet {
		if _, ok := children[b]; !ok {
			different = append(different, b)
		}
	}
	if len(different) != 0 {
		fmt.Fprintf(grammar, " | [%s] %s", markerClass(different), run)
	}
	for _, b := range alphabet {
		tails, ok := children[b]
		if ok && !slices.Contains(tails, "") {
			fmt.Fprintf(grammar, " | %q %s-%02x", string(b), name, b)
		}
	}
	grammar.WriteByte('\n')
	for _, b := range alphabet {
		tails, ok := children[b]
		if ok && !slices.Contains(tails, "") {
			writeChunks(grammar, fmt.Sprintf("%s-%02x", name, b), run, safeTail, alphabet, tails)
		}
	}
}

func markerClass(chars []byte) string {
	var class strings.Builder
	for _, b := range chars {
		fmt.Fprintf(&class, "\\x%02x", b)
	}
	return class.String()
}
