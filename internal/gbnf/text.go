package gbnf

import (
	"fmt"
	"slices"
	"strings"
)

const toolTextRun = "tool-text-run ::= [^<]*\n"

// textBeforeSingleMarker keeps the ordinary-text loop shallow for layouts
// with one call opener. A failed prefix returns directly to the text rule.
func textBeforeSingleMarker(name, marker string) (string, error) {
	if err := validateTextMarker(marker); err != nil {
		return "", err
	}
	var grammar strings.Builder
	fmt.Fprintf(&grammar, "%s ::= [^<]* (\"\" | \"<\" %s-1)\n", name, name)
	for i := 1; i < len(marker); i++ {
		b := marker[i]
		fmt.Fprintf(&grammar, "%s-%d ::= \"\" | [^<\\x%02x] %s | \"<\" %s-1",
			name, i, b, name, name)
		if i+1 < len(marker) {
			fmt.Fprintf(&grammar, " | %q %s-%d", string(b), name, i+1)
		}
		grammar.WriteByte('\n')
	}
	return grammar.String(), nil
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
	run := "tool-text-run"
	if invalidCharacters != "" {
		run = name + "-run"
		fmt.Fprintf(&grammar, "%s ::= [^<%s]*\n", run, invalidCharacters)
	}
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
