package parsers

import (
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/dlclark/regexp2/v2"
	"github.com/dlclark/regexp2/v2/syntax"
	js "github.com/santhosh-tekuri/jsonschema/v6"
)

const glimmerRegexTime = 100 * time.Millisecond

// Keep Unicode character classes (RE2 mode would make \d ASCII-only).
// VERSION0 accepts both named-group spellings and uses a strict \Z.
func glimmerRegexSyntax(pattern string) string {
	var out strings.Builder
	inClass := false
	for len(pattern) > 0 {
		switch {
		case !inClass && strings.HasPrefix(pattern, `(?V0)`):
			pattern = pattern[5:]
			continue
		case pattern[0] == '\\' && len(pattern) > 1:
			if !inClass && strings.HasPrefix(pattern, `\g<`) {
				out.WriteString(`\k`)
			} else if !inClass && pattern[1] == 'Z' {
				out.WriteString(`\z`)
			} else {
				out.WriteString(pattern[:2])
			}
			pattern = pattern[2:]
			continue
		case !inClass && strings.HasPrefix(pattern, `(?P<`):
			out.WriteString(`(?<`)
			pattern = pattern[4:]
			continue
		case !inClass && strings.HasPrefix(pattern, `(?P=`):
			if name, rest, ok := strings.Cut(pattern[4:], ")"); ok {
				out.WriteString(`\k<` + name + `>`)
				pattern = rest
				continue
			}
		case !inClass && pattern[0] == '|':
			// VERSION0 keeps ordered alternatives even if both begin with
			// the same literal. A zero-width assertion prevents the VM's
			// character-set folding from removing that backtracking point.
			out.WriteString(`|(?=[\s\S]|\z)`)
			pattern = pattern[1:]
			continue
		case pattern[0] == '[':
			inClass = true
		case pattern[0] == ']':
			inClass = false
		}
		out.WriteByte(pattern[0])
		pattern = pattern[1:]
	}
	return out.String()
}

type glimmerPattern struct {
	pattern string
	re      *regexp2.Regexp
}

func (p *glimmerPattern) String() string { return p.pattern }

func (p *glimmerPattern) MatchString(s string) bool {
	ok, err := p.re.MatchString(s)
	return err == nil && ok
}

func glimmerCompileRegex(pattern string) (js.Regexp, error) {
	re, err := regexp2.Compile(glimmerRegexSyntax(pattern), regexp2.OptionMaintainCaptureOrder())
	if err != nil {
		return nil, glimmerPatternError(pattern, err)
	}
	re.MatchTimeout = glimmerRegexTime
	return &glimmerPattern{pattern, re}, nil
}

func glimmerPatternError(pattern string, err error) error {
	e, ok := err.(*syntax.Error)
	if !ok {
		return err
	}
	n := utf8.RuneCountInString(pattern)
	switch e.Code {
	case syntax.ErrUnterminatedBracket:
		return fmt.Errorf("unterminated character set at position %d", n)
	case syntax.ErrMissingParen:
		return fmt.Errorf("missing ) at position %d", n)
	case syntax.ErrUnexpectedParen:
		return fmt.Errorf("unbalanced parenthesis at position %d", n-1)
	case syntax.ErrMissingRepeatArgument:
		return errors.New("nothing to repeat at position 0")
	case syntax.ErrReversedCharRange:
		return fmt.Errorf("bad character range at position %d", n-1)
	case syntax.ErrUnrecognizedEscape:
		return fmt.Errorf(`bad escape \%v at position %d`, e.Args[0], n)
	}
	return err
}

var errGlimmerRegex = errors.New("Tool regex validation exceeded its 100 ms budget")

// regexp2's default clock tick is the entire Glimmer deadline. Configure its
// process-wide clock once, before any matches, not concurrently per request.
func init() { regexp2.SetTimeoutCheckPeriod(time.Millisecond) }

func (c *glimmerCoercion) search(pattern, text string) bool {
	if !c.spend(1) {
		return false
	}
	p := c.patterns[pattern]
	if p == nil || c.regex <= 0 {
		c.err = errGlimmerRegex
		return false
	}
	// Match runs synchronously and checks the remaining deadline inside the VM.
	// Keep the program immutable; each search uses its own timeout.
	re := *p.re
	re.MatchTimeout = c.regex
	start := c.now()
	ok, err := re.MatchString(text)
	c.regex -= c.now().Sub(start)
	if err != nil || c.regex < 0 {
		c.err = errGlimmerRegex
		return false
	}
	return ok
}
