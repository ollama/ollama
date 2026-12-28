// Package fileedit prepares the same text replacements for approval and execution.
package fileedit

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

type Plan struct {
	Edits      []Replacement
	replaceAll bool
}

type Replacement struct {
	OldText string
	NewText string
}

type editMatch struct {
	editIndex int
	offset    int
	length    int
	newText   string
}

// Parse accepts arrays, JSON-encoded arrays, and legacy top-level edits.
func Parse(args map[string]any) (Plan, error) {
	replaceAll, _ := args["replace_all"].(bool)

	var edits []Replacement
	if raw, ok := args["edits"]; ok {
		parsed, err := parseEditArray(raw)
		if err != nil {
			return Plan{}, err
		}
		edits = parsed
	}

	// Fold a legacy top-level old_text/new_text pair into edits.
	if oldText, ok := args["old_text"].(string); ok {
		newText, ok := args["new_text"].(string)
		if !ok {
			return Plan{}, fmt.Errorf("new_text parameter is required")
		}
		edits = append(edits, Replacement{OldText: oldText, NewText: newText})
	}

	if len(edits) == 0 {
		return Plan{}, fmt.Errorf("edits parameter is required")
	}
	for i, edit := range edits {
		if edit.OldText == "" {
			if len(edits) == 1 {
				return Plan{}, fmt.Errorf("old_text parameter is required")
			}
			return Plan{}, fmt.Errorf("edits[%d].old_text must not be empty", i)
		}
	}
	if replaceAll && len(edits) != 1 {
		return Plan{}, fmt.Errorf("replace_all only applies to a single edit")
	}
	return Plan{Edits: edits, replaceAll: replaceAll}, nil
}

func parseEditArray(raw any) ([]Replacement, error) {
	if s, ok := raw.(string); ok {
		// Some models serialize array arguments as a JSON string.
		if err := json.Unmarshal([]byte(s), &raw); err != nil {
			return nil, fmt.Errorf("edits must be an array of {old_text, new_text} objects")
		}
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("edits must be an array of {old_text, new_text} objects")
	}

	edits := make([]Replacement, 0, len(items))
	for i, item := range items {
		entry, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("edits[%d] must be an object with old_text and new_text", i)
		}
		oldText, oldOK := editTextArg(entry, "old_text", "oldText")
		newText, newOK := editTextArg(entry, "new_text", "newText")
		if !oldOK || !newOK {
			return nil, fmt.Errorf("edits[%d] must be an object with old_text and new_text", i)
		}
		edits = append(edits, Replacement{OldText: oldText, NewText: newText})
	}
	return edits, nil
}

func editTextArg(entry map[string]any, keys ...string) (string, bool) {
	for _, key := range keys {
		if value, ok := entry[key].(string); ok {
			return value, true
		}
	}
	return "", false
}

func editNotFoundError(path string, editIndex, totalEdits int) error {
	if totalEdits == 1 {
		return fmt.Errorf("old_text was not found in %s", path)
	}
	return fmt.Errorf("edits[%d].old_text was not found in %s", editIndex, path)
}

func editAmbiguousError(path string, editIndex, totalEdits, occurrences int) error {
	if occurrences == 1 {
		return fmt.Errorf("edits[%d].old_text has overlapping matches in %s, provide more surrounding context", editIndex, path)
	}
	if totalEdits == 1 {
		return fmt.Errorf("old_text matched %d times in %s; set replace_all to true to replace every match", occurrences, path)
	}
	return fmt.Errorf("edits[%d].old_text matched %d times in %s; each edit must match exactly once, so provide more surrounding context", editIndex, occurrences, path)
}

// Models usually write \n, also after reading a file with Windows line endings. An
// edit that contains \r chooses its own line endings.
func matchLineEndings(edits []Replacement, content string) []Replacement {
	lines := strings.Count(content, "\n")
	if lines == 0 || strings.Count(content, "\r\n") != lines {
		return edits
	}
	edits = slices.Clone(edits)
	for i, edit := range edits {
		if !strings.Contains(edit.OldText+edit.NewText, "\r") {
			edits[i].OldText = strings.ReplaceAll(edit.OldText, "\n", "\r\n")
			edits[i].NewText = strings.ReplaceAll(edit.NewText, "\n", "\r\n")
		}
	}
	return edits
}

// Apply matches each edit against the original file and returns the proposed
// contents and replacement count without touching the filesystem.
func (p Plan) Apply(path, content string, limit int) (string, int, error) {
	edits := matchLineEndings(p.Edits, content)
	var updated string
	size := len(content)
	replacements := len(edits)
	tooLarge := func() error { return fmt.Errorf("edited content is too large (%d bytes)", size) }
	if p.replaceAll {
		matches := strings.Count(content, edits[0].OldText)
		if matches == 0 {
			return "", 0, fmt.Errorf("old_text was not found in %s", path)
		}
		// Bound the preview as well as the write before expanding every match.
		size += matches * (len(edits[0].NewText) - len(edits[0].OldText))
		if size > limit {
			return "", 0, tooLarge()
		}
		updated = strings.ReplaceAll(content, edits[0].OldText, edits[0].NewText)
		replacements = matches
	} else {
		// Match edits against the original content so their target ranges are unambiguous.
		matched := make([]editMatch, 0, len(edits))
		for i, edit := range edits {
			offset := strings.Index(content, edit.OldText)
			if offset < 0 {
				return "", 0, editNotFoundError(path, i, len(edits))
			}
			// Count skips overlapping matches, e.g. "aba" in "ababa".
			if strings.Contains(content[offset+1:], edit.OldText) {
				return "", 0, editAmbiguousError(path, i, len(edits), strings.Count(content, edit.OldText))
			}
			matched = append(matched, editMatch{
				editIndex: i,
				offset:    offset,
				length:    len(edit.OldText),
				newText:   edit.NewText,
			})
			size += len(edit.NewText) - len(edit.OldText)
		}

		slices.SortFunc(matched, func(a, b editMatch) int { return cmp.Compare(a.offset, b.offset) })
		for i := 1; i < len(matched); i++ {
			prev, cur := matched[i-1], matched[i]
			if prev.offset+prev.length > cur.offset {
				return "", 0, fmt.Errorf("edits[%d] and edits[%d] overlap in %s; merge them into one edit or target disjoint text", prev.editIndex, cur.editIndex, path)
			}
		}

		if size > limit {
			return "", 0, tooLarge()
		}
		var out strings.Builder
		out.Grow(size)
		from := 0
		for _, m := range matched {
			out.WriteString(content[from:m.offset])
			out.WriteString(m.newText)
			from = m.offset + m.length
		}
		out.WriteString(content[from:])
		updated = out.String()
	}

	if updated == content {
		return "", 0, fmt.Errorf("edit produced no changes in %s; replacement text is identical to the original", path)
	}
	return updated, replacements, nil
}
