package parsers

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/dlclark/regexp2/v2"
	"github.com/dlclark/regexp2/v2/syntax"
	js "github.com/santhosh-tekuri/jsonschema/v6"
)

const glimmerRegexTime = 100 * time.Millisecond

// VERSION0 treats [:digit:] as ASCII even though \d is Unicode. Using
// regexp2's RE2 option would change all classes, word boundaries and $.
const (
	glimmerAlpha = `\p{L}\p{Nl}\p{Other_Alphabetic}`
	glimmerGraph = `\p{L}\p{M}\p{N}\p{P}\p{S}\p{Cf}\p{Co}`
)

var glimmerClasses = map[string]struct{ unicode, ascii string }{
	"alnum":  {glimmerAlpha + `0-9`, `a-zA-Z0-9`},
	"alpha":  {glimmerAlpha, `a-zA-Z`},
	"ascii":  {`\x00-\x7f`, `\x00-\x7f`},
	"blank":  {`\t\p{Zs}`, `\t `},
	"cntrl":  {`\p{Cc}`, `\x00-\x1f\x7f`},
	"digit":  {`0-9`, `0-9`},
	"graph":  {glimmerGraph, `!-~`},
	"lower":  {`\p{Ll}\p{Other_Lowercase}`, `a-z`},
	"print":  {glimmerGraph + `\p{Zs}`, ` -~`},
	"punct":  {`\p{P}\p{S}-[\p{Other_Alphabetic}]`, `\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e`},
	"space":  {`\p{White_Space}`, `\t-\r `},
	"upper":  {`\p{Lu}\p{Other_Uppercase}`, `A-Z`},
	"word":   {glimmerAlpha + `\p{M}\p{Nd}\p{Pc}\p{Join_Control}`, `a-zA-Z0-9_`},
	"xdigit": {`a-fA-F0-9`, `a-fA-F0-9`},
}

var (
	glimmerRegexFlags    = regexp.MustCompile(`^\(\?([aimsux]+(?:-[imsx]+)?|-[imsx]+)([:)])`)
	glimmerRegexComment  = regexp.MustCompile(`(?s)^\(\?#(?:[^\\)]|\\.)*\)`)
	glimmerRegexVerbose  = regexp.MustCompile(`^(?:\s|#[^\n]*)+`)
	glimmerRegexGroup    = regexp.MustCompile(`^(?:\(\?P?|\\[gk])<([\pL\pN_]+)>`)
	glimmerRegexRange    = regexp.MustCompile(`^[[:ascii:]]+$`)
	glimmerRegexCase     = regexp.MustCompile(`(?i)^\[\[:(lower|upper):\]\]`)
	glimmerRegexProperty = regexp.MustCompile(`^\\[pP](?:\{[a-zA-Z0-9_=-]+\}|[a-zA-Z])`)
	glimmerPOSIXName     = regexp.MustCompile(`^\[:(\^?)([a-zA-Z]+):\]`)
)

func glimmerRegexSet(name string, ascii, negate bool) string {
	set, ok := glimmerClasses[name]
	if !ok {
		return ""
	}
	if ascii {
		// Don't case-fold ASCII ranges to non-ASCII letters like the Kelvin sign.
		if negate {
			return "(?-i:[^" + set.ascii + "])"
		}
		return "(?-i:[" + set.ascii + "])"
	}
	if negate {
		// Complement the whole set, including any subtractions (punct).
		return `(?:(?![` + set.unicode + `])[\s\S])`
	}
	return "[" + set.unicode + "]"
}

// These escapes have the same meaning inside and outside a character class.
func glimmerRegexEscape(s string, ascii bool) (string, int) {
	switch s[1] {
	case 'h':
		return glimmerRegexSet("blank", ascii, false), 2
	case 'w', 'W':
		return glimmerRegexSet("word", ascii, s[1] == 'W'), 2
	case 's', 'S':
		return glimmerRegexSet("space", ascii, s[1] == 'S'), 2
	case 'd', 'D':
		if ascii {
			return glimmerRegexSet("digit", true, s[1] == 'D'), 2
		}
	case 'p', 'P':
		if ascii {
			if prop := glimmerRegexProperty.FindString(s); prop != "" {
				if s[1] == 'P' {
					return `(?:[^\x00-\x7f]|` + prop + `)`, len(prop)
				}
				return `(?:(?=[\x00-\x7f])` + prop + `)`, len(prop)
			}
		}
	}
	return "", 2
}

// VERSION0 folds an anchored lower/upper property's required first rune, but
// uses the ASCII set for greedy repeats and unanchored searches. A scoped
// (?ai:...) without global ASCII mode keeps Unicode folding throughout.
func glimmerFoldedCaseClass(s string, globalASCII bool) (string, int) {
	m := glimmerRegexCase.FindStringSubmatch(s)
	if m == nil {
		return "", 0
	}
	name, n := strings.ToLower(m[1]), len(m[0])
	folded := glimmerRegexSet(name, false, false)
	if globalASCII && n < len(s) {
		switch s[n] {
		case '+':
			if !strings.HasPrefix(s[n:], "+?") {
				return folded + glimmerRegexSet(name, true, false) + "*", n + 1
			}
		case '*', '?', '{':
			return "", 0
		}
	}
	return folded, n
}

// A named class can itself be complemented. Keep it as a single-character
// alternative: [x[:^digit:]] is a union, not a negation of the enclosing set.
func glimmerRegexClass(s string, ascii, foldASCII bool) (string, int) {
	negated := strings.HasPrefix(s, "[^")
	start := 1
	if negated {
		start++
	}
	var parts []string
	addRange := func(end int) {
		if end > start {
			literal := s[start:end]
			if literal[0] == '^' {
				literal = `\` + literal
			}
			part := "[" + literal + "]"
			if foldASCII {
				// Inspect the decoded characters, but emit the original syntax:
				// an escaped hyphen is a literal, not a range operator.
				if decoded, err := syntax.Unescape(literal); err == nil && glimmerRegexRange.MatchString(decoded) {
					part = `(?:(?=(?-i:[\x00-\x7f]))` + part + `)`
				}
			}
			parts = append(parts, part)
		}
	}
	first := start
	for i := start; i < len(s); {
		var set string
		n := 1
		switch {
		case s[i] == ']' && i > first:
			if len(parts) == 0 && !foldASCII {
				return s[:i+1], i + 1
			}
			addRange(i)
			union := strings.Join(parts, "|")
			if negated {
				return `(?:(?!` + union + `)[\s\S])`, i + 1
			}
			if len(parts) > 1 {
				// A set consumes one rune, even if several members match.
				union = "(?>" + union + ")"
			}
			return union, i + 1
		case s[i] == '\\' && i+1 < len(s):
			set, n = glimmerRegexEscape(s[i:], ascii)
		case s[i] == '[':
			if m := glimmerPOSIXName.FindStringSubmatch(s[i:]); m != nil {
				set = glimmerRegexSet(strings.ToLower(m[2]), ascii, m[1] != "")
				if set != "" {
					n = len(m[0])
				}
			}
		}
		if set != "" {
			addRange(i)
			parts = append(parts, set)
			start = i + n
		}
		i += n
	}
	return s, len(s) // Leave unterminated sets to the compiler.
}

type glimmerRegexSource struct {
	strings.Builder
	globalASCII, globalUnicode bool
}

// VERSION0 accepts both named-group spellings and uses a strict \Z.
func glimmerRegexSyntax(pattern string) *glimmerRegexSource {
	var out glimmerRegexSource
	type mode struct{ ascii, verbose, fold bool }
	var scopes []mode
	var flags mode
	var anchored bool
	for len(pattern) > 0 {
		if strings.HasPrefix(pattern, `(?#`) {
			// Keep the token boundary, but don't translate comment text. Unlike
			// regexp2, VERSION0 allows an escaped ')' inside the comment.
			comment := glimmerRegexComment.FindString(pattern)
			if comment == "" {
				out.WriteString(`(?#`) // Let the compiler report the missing ')'.
				return &out
			}
			out.WriteString(strings.ReplaceAll(comment[:len(comment)-1], `\)`, ""))
			out.WriteByte(')')
			pattern = pattern[len(comment):]
			continue
		}
		if flags.verbose {
			if ignored := glimmerRegexVerbose.FindString(pattern); ignored != "" {
				out.WriteString(ignored)
				pattern = pattern[len(ignored):]
				continue
			}
		}

		// Literal and range folding uses the global encoding, not a scoped (?a:...).
		foldASCII := out.globalASCII && flags.fold
		afterAnchor := anchored
		anchored = pattern[0] == '^' || strings.HasPrefix(pattern, `\A`)
		if foldASCII {
			// Treat k and \x6b alike. Only consume a literal if its Unicode
			// fold escapes ASCII; leave regex escapes like \d to the switch.
			r, _, rest, err := strconv.UnquoteChar(pattern, 0)
			if err == nil && r < utf8.RuneSelf && unicode.SimpleFold(unicode.ToLower(r)) >= utf8.RuneSelf {
				out.WriteString(`(?-i:[` + string(unicode.ToLower(r)) + string(unicode.ToUpper(r)) + `])`)
				pattern = rest
				continue
			}
		}
		switch {
		case pattern[0] == '[':
			var set string
			var n int
			if flags.ascii && flags.fold && (!out.globalASCII || afterAnchor) {
				set, n = glimmerFoldedCaseClass(pattern, out.globalASCII)
			}
			if n == 0 {
				set, n = glimmerRegexClass(pattern, flags.ascii, foldASCII)
			}
			out.WriteString(set)
			pattern = pattern[n:]
			continue
		case strings.HasPrefix(pattern, `(?V0)`):
			pattern = pattern[5:]
			continue
		case pattern[0] == '\\' && len(pattern) > 1:
			set, n := glimmerRegexEscape(pattern, flags.ascii)
			switch {
			case set != "":
				out.WriteString(set)
			case pattern[1] == 'b' || pattern[1] == 'B':
				// Use the same word membership for \b and \w.
				w := glimmerRegexSet("word", flags.ascii, false)
				boundary := `(?:(?<!` + w + `)(?=` + w + `)|(?<=` + w + `)(?!` + w + `))`
				if pattern[1] == 'B' {
					boundary = "(?!" + boundary + ")"
				}
				out.WriteString(boundary)
			case strings.HasPrefix(pattern, `\g<`) || strings.HasPrefix(pattern, `\k<`):
				// A group name isn't a sequence of case-folded literals.
				n = max(n, len(glimmerRegexGroup.FindString(pattern)))
				out.WriteString(`\k` + pattern[2:n])
			case pattern[1] == 'Z':
				out.WriteString(`\z`)
			default:
				out.WriteString(pattern[:2])
			}
			pattern = pattern[n:]
			continue
		case strings.HasPrefix(pattern, `(?P=`):
			if name, rest, ok := strings.Cut(pattern[4:], ")"); ok {
				out.WriteString(`\k<` + name + `>`)
				pattern = rest
				continue
			}
		case pattern[0] == '(':
			if m := glimmerRegexFlags.FindStringSubmatch(pattern); m != nil {
				if m[2] == ":" {
					scopes = append(scopes, flags)
				}
				on, off, _ := strings.Cut(m[1], "-")
				a, u := strings.Contains(on, "a"), strings.Contains(on, "u")
				if len(scopes) == 0 {
					out.globalASCII = out.globalASCII || a
					out.globalUnicode = out.globalUnicode || u
				}
				if a || u {
					flags.ascii = a
				}
				flags.verbose = (flags.verbose || strings.Contains(on, "x")) && !strings.Contains(off, "x")
				flags.fold = (flags.fold || strings.Contains(on, "i")) && !strings.Contains(off, "i")
				other := strings.ReplaceAll(strings.ReplaceAll(m[1], "a", ""), "u", "")
				if other != "" || m[2] == ":" {
					out.WriteString("(?" + other + m[2])
				}
				pattern = pattern[len(m[0]):]
				continue
			}
			scopes = append(scopes, flags)
			if m := glimmerRegexGroup.FindStringSubmatch(pattern); m != nil {
				out.WriteString(`(?<` + m[1] + `>`)
				pattern = pattern[len(m[0]):]
				continue
			}
		case pattern[0] == ')' && len(scopes) > 0:
			flags = scopes[len(scopes)-1]
			scopes = scopes[:len(scopes)-1]
		case pattern[0] == '|':
			// VERSION0 keeps ordered alternatives even if both begin with
			// the same literal. A zero-width assertion prevents the VM's
			// character-set folding from removing that backtracking point.
			out.WriteString(`|(?=[\s\S]|\z)`)
			pattern = pattern[1:]
			continue
		}
		out.WriteByte(pattern[0])
		pattern = pattern[1:]
	}
	return &out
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
	src := glimmerRegexSyntax(pattern)
	if src.globalASCII && src.globalUnicode {
		return nil, errors.New("ASCII, LOCALE and UNICODE flags are mutually incompatible")
	}
	re, err := regexp2.Compile(src.String(), regexp2.OptionMaintainCaptureOrder())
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
