package parsers

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Grammar returns a GBNF grammar for the whole reply, or "" without tools. It only
// limits the syntax of calls, not which tool or arguments the model picks.
// Thoughts are plain text to it, so it also fits a reply that starts inside one,
// as after a tool result.
func (p *Gemma4Parser) Grammar() string {
	if len(p.tools) == 0 {
		return ""
	}
	name := gemma4ToolName
	var keys []string
	for _, tool := range p.tools {
		if n := tool.Function.Name; n != "" && !gemma4ToolNameRe.MatchString(n) {
			name += " | " + strconv.Quote(n)
		}
		for key := range tool.Function.Parameters.Properties.All() {
			keys = append(keys, strconv.Quote(key+":"))
		}
	}
	slices.Sort(keys)

	// An argument's list of objects may end without its "]", but only before
	// another of the tools' arguments. With any key there gemma4:12b writes junk,
	// and before the final "}" gemma4:e4b ends calls early.
	arg := `arg ::= value ("," key arg)?`
	if len(keys) > 0 {
		arg += ` | "[" object ("," " "? object)* "," (` + strings.Join(slices.Compact(keys), " | ") + `) arg`
	}
	return gemma4Grammar + arg + "\nname ::= " + name + "\n"
}

// Gemma writes a name bare, up to the "{". gemma4:12b and gemma4:26b sometimes
// write a shell command there, which may never end without a limit. Most APIs
// allow 128 characters. A tool whose own name doesn't fit is listed instead.
const gemma4ToolName = `[^(){}<>"\x00-\x20\x7f]{1,128}`

var gemma4ToolNameRe = regexp.MustCompile("^" + gemma4ToolName + "$")

// Keep the bare key and hex classes inline so their masks can be precomputed.
// Bare keys allow spaces only between characters.
const gemma4KeyChar = `[^:=,{}<>"\\\x5B\x5D\x00-\x20]`

// A bare "<|tool_call>" can appear in prose, but "call" after it has to go on to
// a name. gemma4:e4b sometimes writes "call{", which would show up as text.
// tN, sN and uN track prefixes of the tool opener and string delimiter. Keep
// mismatches directly tail recursive so the previous state can be discarded.
//
// A call in Markdown code is text too, as in Gemma4Parser.inCode. A gap is a space,
// "(" or "*". After "<channel|>", which can end a thought in any of these rules,
// and after a call without its tag, the text starts over on a new line.
//
// A list's "]" may also close an object the model left open. gemma4:12b often
// drops that "}" after code that ends in one, and the parser puts it back.
// Keep the list rules unambiguous, or llama.cpp's stacks multiply with nesting.
//
// The open rules let a call end inside a string the model forgot to close, which
// the parser also repairs. Otherwise that string swallows the rest of the reply.
// They go three objects deep, since llama.cpp's stacks grow with every level that
// could be left open.
const gemma4Grammar = `root ::= line (call line)*
call ::= "<|tool_call>call:" name (args | open1) "<tool_call|>"
args ::= "{" (key arg)? "}"
object ::= "{" (key value ("," key value)*)? "}"
array ::= "[" "]" | "[" item
item ::= "{" "}" more | "{" key value fields | non-object more
fields ::= "," key value fields | "}" more | "]"
more ::= "," " "? item | "]"
open1 ::= open-key (open-string | open2)
open2 ::= open-key (open-string | open3)
open3 ::= open-key open-string
open-key ::= "{" (key value ",")* key ("[" (value ",")*)?
open-string ::= "<|\"|>" u0
key ::= json-string ":" | ` + gemma4KeyChar + ` ([^:=,{}<>"\\\x5B\x5D\x00-\x1F]* ` + gemma4KeyChar + `)? ":"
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
u0 ::= [^<] u0 | "<" u1 | ""
u1 ::= [^<|] u0 | "<" u1 | "|" u2 | ""
u2 ::= [^<"] u0 | "<" u1 | "\"" u3 | ""
u3 ::= [^<|] u0 | "<" u1 | "|" u4 | ""
u4 ::= [^<>] u0 | "<" u1 | ""
line ::= [^<\x60\t\n (*] text | [\t\n ] line | "\x60" tick | [(*] gap | "<" t1 | ""
tick ::= [^\x60\n] code | "\x60" ticks | "\n" line | "<channel|>" line | ""
ticks ::= [^<\x60\t\n (*] text | "\x60" fence | [\t (*] gap | "\n" line | "<" t1 | ""
fence ::= [^\n] fence | "\n" block | "<channel|>" line | ""
block ::= [^\x60\t\n ] block-text | [\t\n ] block | "\x60" block-tick | "<channel|>" line | ""
block-text ::= [^\n] block-text | "\n" block | "<channel|>" line | ""
block-tick ::= [^\x60\n] block-text | "\x60" block-ticks | "\n" block | "<channel|>" line | ""
block-ticks ::= [^\x60\n] block-text | "\x60" text | "\n" block | "<channel|>" line | ""
code ::= [^\x60\n] code | "\x60" text | "\n" line | "<channel|>" line | ""
gap ::= [^<\x60\t\n (*] text | "\x60" code | [\t (*] gap | "\n" line | "<" t1 | ""
text ::= [^<\t\n (*] text | [\t (*] gap | "\n" line | "<" t1 | ""
t1 ::= [^<|\t\n (*] text | "|" t2 | "channel|>" line | "tool_call|>" line | [\t (*] gap | "\n" line | "<" t1 | ""
t2 ::= [^<t\t\n (*] text | "t" t3 | "channel>" line | [\t (*] gap | "\n" line | "<" t1 | ""
t3 ::= [^<o\t\n (*] text | "o" t4 | [\t (*] gap | "\n" line | "<" t1 | ""
t4 ::= [^<o\t\n (*] text | "o" t5 | [\t (*] gap | "\n" line | "<" t1 | ""
t5 ::= [^<l\t\n (*] text | "l" t6 | [\t (*] gap | "\n" line | "<" t1 | ""
t6 ::= [^<_\t\n (*] text | "_" t7 | [\t (*] gap | "\n" line | "<" t1 | ""
t7 ::= [^<c\t\n (*] text | "c" t8 | [\t (*] gap | "\n" line | "<" t1 | ""
t8 ::= [^<a\t\n (*] text | "a" t9 | [\t (*] gap | "\n" line | "<" t1 | ""
t9 ::= [^<l\t\n (*] text | "l" t10 | [\t (*] gap | "\n" line | "<" t1 | ""
t10 ::= [^<l\t\n (*] text | "l" t11 | [\t (*] gap | "\n" line | "<" t1 | ""
t11 ::= [^<>\t\n (*] text | ">" t12 | [\t (*] gap | "\n" line | "<" t1 | ""
t12 ::= [^<c\t\n (*] text | "c" t13 | [\t (*] gap | "\n" line | "<" t1 | ""
t13 ::= [^<a\t\n (*] text | "a" t14 | [\t (*] gap | "\n" line | "<" t1 | ""
t14 ::= [^<l\t\n (*] text | "l" t15 | [\t (*] gap | "\n" line | "<" t1 | ""
t15 ::= [^<l\t\n (*] text | [\t (*] gap | "\n" line | "<" t1 | ""
`
