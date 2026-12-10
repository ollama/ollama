package llm

import (
	"strings"
	"testing"
)

// TestRenameGrammarRule checks that only rule names change, not the same word
// in a comment, a string, a character class or a longer name.
func TestRenameGrammarRule(t *testing.T) {
	grammar := "# root stays in a comment\n" +
		"root ::= \"root\" | [root] | \"[\" root \"]\" | root-item\n" +
		"root-item ::= \"\\\"root\\\"\" root\n"
	want := "# root stays in a comment\n" +
		"out ::= \"root\" | [root] | \"[\" out \"]\" | root-item\n" +
		"root-item ::= \"\\\"root\\\"\" out\n"
	if got := renameGrammarRule(grammar, "root", "out"); got != want {
		t.Errorf("renamed grammar:\n%s\nwant:\n%s", got, want)
	}
}

// TestThinkingGrammarRules checks the emitted rules: every prefix state may
// end the response, completing the closing leads to the renamed format root,
// the format grammar's other rules keep their names, and the added rules
// avoid a prefix the format grammar already uses.
func TestThinkingGrammarRules(t *testing.T) {
	format := "root ::= \"{\" space \"}\"\nspace ::= | \" \"\n"
	grammar := thinkingGrammar([]string{"</think>"}, format)
	for _, want := range []string{
		"root ::= ollama-thinking-0\n",
		"ollama-thinking-0 ::= | [^<] ollama-thinking-0 | [<] ollama-thinking-1\n",
		"ollama-thinking-7 ::= | [^<>] ollama-thinking-0 | [<] ollama-thinking-1 | [>] ollama-format\n",
		"ollama-format ::= \"{\" space \"}\"\nspace ::= | \" \"\n",
	} {
		if !strings.Contains(grammar, want) {
			t.Errorf("grammar lacks %q:\n%s", want, grammar)
		}
	}

	grammar = thinkingGrammar([]string{"</think>"}, "root ::= ollama-x\nollama-x ::= \"{}\"\n")
	if !strings.HasPrefix(grammar, "root ::= ollama-ollama-thinking-0\n") || !strings.Contains(grammar, "ollama-ollama-format ::= ollama-x\n") {
		t.Errorf("grammar does not avoid the format's rule prefix:\n%s", grammar)
	}
}
