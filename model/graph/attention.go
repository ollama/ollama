package graph

import "fmt"

// Attention dispatches an archived leaf using the retained native KVHistory.
// Inputs are Q,K,V; array cases receive the resolved mask as a fourth operand.
type Attention struct {
	Cache string          `json:"cache"`
	Mask  string          `json:"mask"`
	Cases []AttentionCase `json:"cases"`
}

// AttentionCase uses native modes ("", "causal", "array") and kernel window.
type AttentionCase struct {
	Mode   string   `json:"mode"`
	Window int      `json:"window"`
	Call   Function `json:"call"`
}

func (a Attention) validate(inputs, context int) error {
	if inputs != 3 {
		return fmt.Errorf("attention requires exactly Q,K,V inputs")
	}
	if !validName(a.Cache) {
		return fmt.Errorf("invalid attention owner")
	}
	if a.Mask != "none" && a.Mask != "causal" {
		return fmt.Errorf("invalid attention mask")
	}
	if len(a.Cases) == 0 || len(a.Cases) > 4 {
		return fmt.Errorf("attention case count limit")
	}
	seen := map[struct {
		mode   string
		window int
	}]bool{}
	for _, c := range a.Cases {
		if c.Mode != "" && c.Mode != "causal" && c.Mode != "array" || c.Window < 0 || c.Window > context || c.Mode != "causal" && c.Window != 0 {
			return fmt.Errorf("invalid attention dispatch mode/window")
		}
		key := struct {
			mode   string
			window int
		}{c.Mode, c.Window}
		if seen[key] {
			return fmt.Errorf("duplicate attention dispatch case")
		}
		seen[key] = true
		n := 3
		if c.Mode == "array" {
			n++
		}
		if err := c.Call.validate(n); err != nil {
			return fmt.Errorf("attention: %w", err)
		}
		if c.Call.OutputCount != 1 {
			return fmt.Errorf("attention requires one output")
		}
	}
	return nil
}

func (p Profile) validateAttentionCases(caches []Cache, context, minWrite, maxWrite, minQuery, maxQuery int) error {
	owners := map[string]Cache{}
	for _, c := range caches {
		owners[c.Name] = c
	}
	for _, s := range p.Program.Steps {
		a := s.Attention
		if a == nil {
			continue
		}
		if minQuery == 0 {
			return fmt.Errorf("context-only forward forbids attention")
		}
		c := owners[a.Cache]
		type dispatch struct {
			mode   string
			window int
		}
		allowed, required := map[dispatch]bool{}, map[dispatch]bool{}
		need := func(mode string, window int) { key := dispatch{mode, window}; allowed[key], required[key] = true, true }
		if a.Mask == "none" {
			need("", 0)
			if c.Kind == "rotating_kv" && maxWrite > 1 && context > c.Window {
				need("array", 0)
			}
		} else {
			if minQuery == 1 {
				need("", 0)
			}
			if maxQuery > 1 {
				need("causal", c.Window)
			}
			if c.Kind == "rotating_kv" && minQuery == 1 && maxWrite > 1 && context > c.Window {
				need("array", 0)
			}
		}
		if c.Kind == "rotating_kv" && minWrite > c.Window {
			// Writes wider than the window cannot use no-mask dispatch.
			// Keep it allowed for existing complete banks.
			delete(required, dispatch{"", 0})
		}
		for _, branch := range a.Cases {
			key := dispatch{branch.Mode, branch.Window}
			if !allowed[key] {
				return fmt.Errorf("invalid attention dispatch for owner %q", a.Cache)
			}
			delete(required, key)
		}
		if len(required) != 0 {
			return fmt.Errorf("incomplete attention coverage for owner %q", a.Cache)
		}
	}
	return nil
}
