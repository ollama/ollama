package mcpclient

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"unicode"

	"github.com/ollama/ollama/agent"
)

func (c *connection) search(server, query string) string {
	type match struct {
		tool  agent.Tool
		score int
	}
	var matches []match
	prefix := "mcp__" + server + "__"
	terms := strings.FieldsFunc(strings.ToLower(query), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	for _, t := range c.Tools {
		name := strings.ToLower(strings.TrimPrefix(t.Name(), prefix))
		desc := strings.ToLower(t.Description())
		score := 0
		for _, term := range terms {
			if strings.Contains(name, term) {
				score += 6
			}
			if strings.Contains(desc, term) {
				score += 2
			}
			if _, ok := t.Schema().Parameters.Properties.Get(term); ok {
				score++
			}
		}
		if score > 0 || len(terms) == 0 {
			matches = append(matches, match{t, score})
		}
	}
	slices.SortFunc(matches, func(a, b match) int {
		return cmp.Or(cmp.Compare(b.score, a.score), strings.Compare(a.tool.Name(), b.tool.Name()))
	})
	if len(matches) == 0 {
		return "No matching tools. Try shorter keywords."
	}
	var result strings.Builder
	for _, m := range matches[:min(4, len(matches))] {
		t := m.tool
		name := strings.TrimPrefix(t.Name(), prefix)
		desc := []rune(strings.Join(strings.Fields(t.Description()), " "))
		fn := t.Schema()
		var fields []string
		for key, prop := range fn.Parameters.Properties.All() {
			if len(fields) >= 12 {
				fields = append(fields, "…")
				break
			}
			field := key + "=" + strings.Join(prop.Type, "|")
			if !slices.Contains(fn.Parameters.Required, key) {
				field += "?"
			}
			fields = append(fields, field)
		}
		line := fmt.Sprintf("mcp call %s %s %s\n%s\n", server, name, strings.Join(fields, " "), string(desc[:min(160, len(desc))]))
		if result.Len()+len(line) > 1800 {
			break
		}
		result.WriteString(line)
		c.discovered[t.Name()] = t
	}
	return strings.TrimSpace(result.String())
}
