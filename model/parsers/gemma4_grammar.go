package parsers

import "strings"

// ToolCallGrammar checks the syntax of a call independently of which tool
// or arguments the model picks. The prompt is the final, rendered prompt.
// A runner that accepts a prefix can reuse the compiled grammar when the
// renderer has already opened the thought in the prompt.
func (p *Gemma4Parser) ToolCallGrammar(prompt string, canPrefill bool) (grammar, prefix string) {
	if len(p.tools) == 0 {
		return "", ""
	}
	if !p.thinkingEnabled {
		return gemma4ToolCallGrammar, ""
	}
	if p.state == Gemma4CollectingThinking {
		const open = gemma4ThinkingOpenTag + "thought\n"
		if strings.HasSuffix(prompt, open) {
			if canPrefill {
				return gemma4ThinkingGrammar, open
			}
			return "root ::= t0 \"<channel|>\" response\n" + gemma4ThinkingRules, ""
		}
		// Truncation can leave a tool result without the assistant turn
		// that would have opened the next thought.
		p.state = Gemma4CollectingContent
	}
	return gemma4ThinkingGrammar, ""
}

const gemma4ThinkingGrammar = "root ::= response\n" + gemma4ThinkingRules

const gemma4ToolCallGrammar = `root ::= t0 (call t0)*
t2 ::= [^<t] t0 | "<" t1 | "t" t3 | ""
` + gemma4ToolCallRules

// Only thinking requests need to distinguish <|channel> from <|tool_call>.
// A thought, including one opened by the renderer, must close before a call.
const gemma4ThinkingRules = `response ::= t0 ((call | thought) t0)*
thought ::= "<|channel>" t0 "<channel|>"
t2 ::= [^<tc] t0 | "<" t1 | "t" t3 | "c" c3 | ""
c3 ::= [^<h] t0 | "<" t1 | "h" c4 | ""
c4 ::= [^<a] t0 | "<" t1 | "a" c5 | ""
c5 ::= [^<n] t0 | "<" t1 | "n" c6 | ""
c6 ::= [^<n] t0 | "<" t1 | "n" c7 | ""
c7 ::= [^<e] t0 | "<" t1 | "e" c8 | ""
c8 ::= [^<l] t0 | "<" t1 | "l" c9 | ""
c9 ::= [^<>] t0 | "<" t1 | ""
` + gemma4ToolCallRules

// Keep the name, bare key and hex classes inline so their masks can be
// precomputed. Names and bare keys allow spaces only between characters.
const (
	gemma4NameChar = `[^(){}<>"\x00-\x20\x7f]`
	gemma4Name     = gemma4NameChar + ` ([^(){}<>"\x00-\x1f\x7f]* ` + gemma4NameChar + `)?`
	gemma4KeyChar  = `[^:,{}<>"\\\x5B\x5D\x00-\x20]`
)

// Match the entire "<|tool_call>call:" opener so a bare tag can appear in prose.
// tN, cN and sN track prefixes of the tool opener, channel opener and
// string delimiter. Keep mismatches directly tail recursive so the previous
// state can be discarded.
//
// A list's "]" may also close an object the model left open. gemma4:12b often
// drops that "}" after code that ends in one, and the parser puts it back.
// Keep the list rules unambiguous, or llama.cpp's stacks multiply with nesting.
const gemma4ToolCallRules = `call ::= "<|tool_call>call:" ` + gemma4Name + ` object "<tool_call|>"
object ::= "{" (key value ("," key value)*)? "}"
array ::= "[" "]" | "[" item
item ::= "{" "}" more | "{" key value fields | non-object more
fields ::= "," key value fields | "}" more | "]"
more ::= "," item | "]"
key ::= json-string ":" | ` + gemma4KeyChar + ` ([^:,{}<>"\\\x5B\x5D\x00-\x1F]* ` + gemma4KeyChar + `)? ":"
value ::= object | non-object
non-object ::= string | json-string | number | array | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
json-string ::= "\"" json-text
json-text ::= [^"\\\x00-\x1f] json-text | "\\" ["\\/bfnrt] json-text | "\\u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] json-text | "\""
string ::= "<|\"|>" s0
s0 ::= [^<] s0 | "<" s1
s1 ::= [^<|] s0 | "<" s1 | "|" s2
s2 ::= [^<"] s0 | "<" s1 | "\"" s3
s3 ::= [^<|] s0 | "<" s1 | "|" s4
s4 ::= [^<>] s0 | "<" s1 | ">"
t0 ::= [^<] t0 | "<" t1 | ""
t1 ::= [^<|] t0 | "<" t1 | "|" t2 | ""
t3 ::= [^<o] t0 | "<" t1 | "o" t4 | ""
t4 ::= [^<o] t0 | "<" t1 | "o" t5 | ""
t5 ::= [^<l] t0 | "<" t1 | "l" t6 | ""
t6 ::= [^<_] t0 | "<" t1 | "_" t7 | ""
t7 ::= [^<c] t0 | "<" t1 | "c" t8 | ""
t8 ::= [^<a] t0 | "<" t1 | "a" t9 | ""
t9 ::= [^<l] t0 | "<" t1 | "l" t10 | ""
t10 ::= [^<l] t0 | "<" t1 | "l" t11 | ""
t11 ::= [^<>] t0 | "<" t1 | ">" t12 | ""
t12 ::= [^<c] t0 | "<" t1 | "c" t13 | ""
t13 ::= [^<a] t0 | "<" t1 | "a" t14 | ""
t14 ::= [^<l] t0 | "<" t1 | "l" t15 | ""
t15 ::= [^<l] t0 | "<" t1 | "l" t16 | ""
t16 ::= [^<:] t0 | "<" t1 | ""
`
