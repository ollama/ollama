package decision

import (
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/llm"
)

// Keep the original JSON for the checkpoint's prompt. The answer decoder needs
// the same option order, not the single-token codes from decision.json.
func encodeNemotron(req Request, c *Compiled) error {
	if req.Questions.Len() < 1 || req.Questions.Len() > 64 {
		return fmt.Errorf("questions must contain 1–64 fields")
	}
	if len(req.Images) != 0 || len(req.Videos) != 0 {
		return fmt.Errorf("Nemotron decision requires text input")
	}
	if !json.Valid(req.State) {
		return fmt.Errorf("state is required")
	}
	native := &llm.NativeDecision{State: req.State}
	for name, q := range req.Questions.All() {
		if name == "" {
			return fmt.Errorf("question name is required")
		}
		choices, err := NemotronChoices(q)
		if err != nil {
			return fmt.Errorf("question %q: %w", name, err)
		}
		raw, err := json.Marshal(q)
		if err != nil {
			return err
		}
		native.Questions = append(native.Questions, llm.NativeQuestion{Name: name, Question: raw})
		c.fields = append(c.fields, compiledField{Field: Field{Name: name, Choices: choices}, typ: q.Type})
	}
	c.Request.Native = native
	return nil
}

// NemotronChoices returns the checkpoint's ordered options. Descriptions can
// be arbitrary JSON, including explicit nulls and nested, ordered objects.
func NemotronChoices(q Question) ([]Choice, error) {
	if len(q.Instructions) == 0 {
		return nil, fmt.Errorf("instructions are required")
	}
	var choices []Choice
	switch q.Type {
	case "choice":
		var criteria orderedmap.Map[string, json.RawMessage]
		if err := json.Unmarshal(q.Criteria, &criteria); err != nil {
			return nil, fmt.Errorf("choice criteria must be an object")
		}
		for key, value := range criteria.All() {
			if key == "" {
				return nil, fmt.Errorf("choice keys must not be empty")
			}
			choices = append(choices, Choice{Value: key, Description: value})
		}
	case "score":
		var levels []json.RawMessage
		if err := json.Unmarshal(q.Criteria, &levels); err != nil {
			return nil, fmt.Errorf("score criteria must be an array")
		}
		for i, level := range levels {
			choices = append(choices, Choice{Value: strconv.Itoa(i), Description: level})
		}
	case "noul":
		criteria := map[string]json.RawMessage{}
		if len(q.Criteria) > 0 {
			if err := json.Unmarshal(q.Criteria, &criteria); err != nil {
				return nil, fmt.Errorf("noul criteria must be an object")
			}
		}
		for k := range criteria {
			if k != "false" && k != "true" {
				return nil, fmt.Errorf("unknown noul criterion %q", k)
			}
		}
		for i, desc := range []string{"No, the condition does not hold.", "Yes, the condition holds."} {
			option := Choice{Value: i == 1, Description: desc}
			if raw, ok := criteria[strconv.FormatBool(i == 1)]; ok {
				option.Description = raw
			}
			choices = append(choices, option)
		}
	default:
		return nil, fmt.Errorf("type must be choice, noul, or score")
	}
	if len(choices) < 2 || len(choices) > 256 {
		return nil, fmt.Errorf("criteria must contain 2–256 options")
	}
	return choices, nil
}
