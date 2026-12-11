package parsers

// ToolCallGrammar returns a GBNF grammar for the whole response that keeps
// tool calls well formed. Text is free until the model starts a call; the
// call must then be written the way the renderer writes it. It checks the
// format, not which tool or arguments the model picks.
func (p *Gemma4Parser) ToolCallGrammar() string {
	if len(p.tools) == 0 {
		return ""
	}
	return gemma4ToolCallGrammar
}

// Calls are written as Gemma 4's chat template writes them: bare keys,
// <|"|> strings and no spaces. Text outside a call never contains
// <|tool_call> (rule tN has read its first N characters) and a string never
// contains <|"|>. Both recurse rather than use ( … )? or ( … )* groups,
// which XGrammar cannot follow at a constant cost per token.
const gemma4ToolCallGrammar = `root ::= t0 (call t0)*
call ::= "<|tool_call>call:" [^(){}<>"\n ]+ object "<tool_call|>"
object ::= "{" (key value ("," key value)*)? "}"
array ::= "[" (value ("," value)*)? "]"
key ::= [^:,{}<>"\U0000005B\U0000005D\n]+ ":"
value ::= string | number | object | array | "true" | "false" | "null"
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
string ::= "<|\"|>" s0
s0 ::= [^<] s0 | "<" s1
s1 ::= [^<|] s0 | "<" s1 | "|" s2
s2 ::= [^<"] s0 | "<" s1 | "\"" s3
s3 ::= [^<|] s0 | "<" s1 | "|" s4
s4 ::= [^<>] s0 | "<" s1 | ">"
t0 ::= [^<] t0 | "<" t1 | ""
t1 ::= [^<|] t0 | "<" t1 | "|" t2 | ""
t2 ::= [^<t] t0 | "<" t1 | "t" t3 | ""
t3 ::= [^<o] t0 | "<" t1 | "o" t4 | ""
t4 ::= [^<o] t0 | "<" t1 | "o" t5 | ""
t5 ::= [^<l] t0 | "<" t1 | "l" t6 | ""
t6 ::= [^<_] t0 | "<" t1 | "_" t7 | ""
t7 ::= [^<c] t0 | "<" t1 | "c" t8 | ""
t8 ::= [^<a] t0 | "<" t1 | "a" t9 | ""
t9 ::= [^<l] t0 | "<" t1 | "l" t10 | ""
t10 ::= [^<l] t0 | "<" t1 | "l" t11 | ""
t11 ::= [^<>] t0 | "<" t1 | ""
`
