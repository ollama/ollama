package graph

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Cache declares one mutable owner; shared consumers reference its state ports.
type Cache struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Key       string `json:"key,omitempty"`
	Value     string `json:"value,omitempty"`
	Conv      string `json:"conv,omitempty"`
	Recurrent string `json:"recurrent,omitempty"`
	Window    int    `json:"window,omitempty"`
}

func rejectLegacyCacheJSON(data []byte, version int) error {
	if version != LegacyVersion && version != Version {
		return nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	for name, value := range fields {
		if strings.EqualFold(name, "caches") {
			return fmt.Errorf("cache bindings require version 3")
		}
		if !strings.EqualFold(name, "states") {
			continue
		}
		var states []map[string]json.RawMessage
		if err := json.Unmarshal(value, &states); err != nil {
			return err
		}
		for _, s := range states {
			for name := range s {
				if strings.EqualFold(name, "init") || strings.EqualFold(name, "cursor") {
					return fmt.Errorf("cache bindings require version 3")
				}
			}
		}
	}
	return nil
}

func (d Descriptor) validateCaches(states map[string]State) error {
	if d.Version != CacheVersion && d.Version != ModelContextVersion && d.Version != MTPVersion && !d.nativePrograms() {
		if d.Caches != nil {
			return fmt.Errorf("cache bindings require version 3")
		}
		for _, s := range d.States {
			if s.Init != "" || s.Cursor != "" {
				return fmt.Errorf("cache bindings require version 3")
			}
		}
		return nil
	}
	if len(d.Caches) > 2048 {
		return fmt.Errorf("cache binding count limit")
	}
	names, components, cursors := map[string]bool{}, map[string]string{}, map[string]string{}
	for _, c := range d.Caches {
		if !validName(c.Name) || names[c.Name] {
			return fmt.Errorf("invalid/duplicate cache name %q", c.Name)
		}
		names[c.Name] = true
		if d.Version == NativeVersion && c.Kind != "kv" && c.Kind != "recurrent" {
			return fmt.Errorf("version 6 does not support cache kind %q", c.Kind)
		}
		var slots []string
		switch c.Kind {
		case "kv", "rotating_kv":
			if c.Conv != "" || c.Recurrent != "" || c.Key == "" || c.Value == "" {
				return fmt.Errorf("cache %s: invalid component fields", c.Name)
			}
			slots = []string{c.Key, c.Value}
		case "recurrent":
			if c.Key != "" || c.Value != "" || c.Conv == "" || c.Recurrent == "" {
				return fmt.Errorf("cache %s: invalid component fields", c.Name)
			}
			slots = []string{c.Conv, c.Recurrent}
		default:
			return fmt.Errorf("unsupported cache kind %q", c.Kind)
		}
		if c.Kind == "rotating_kv" {
			if c.Window < 1 || c.Window > d.ContextLength {
				return fmt.Errorf("cache %s: invalid window", c.Name)
			}
		} else if c.Window != 0 {
			return fmt.Errorf("cache %s: unexpected window", c.Name)
		}
		for _, name := range slots {
			if _, ok := states[name]; !ok {
				return fmt.Errorf("cache %s: unknown component %q", c.Name, name)
			}
			if components[name] != "" {
				return fmt.Errorf("duplicate component ownership %q", name)
			}
			components[name] = c.Name
		}
	}
	for _, c := range d.Caches {
		if d.Version != CacheVersion || c.Kind != "rotating_kv" {
			continue
		}
		for _, name := range []string{c.Key, c.Value} {
			cursor := states[name].Cursor
			if components[cursor] != "" {
				return fmt.Errorf("component/cursor collision %q", cursor)
			}
			if owner := cursors[cursor]; owner != "" && owner != c.Name {
				return fmt.Errorf("duplicate cursor ownership %q", cursor)
			}
			s, ok := states[cursor]
			if !ok || s.Init != "history_cursor" || s.DType != "I32" || !slices.Equal(s.Shape, []int{d.ContextLength + 2}) || s.HistoryAxis != nil || s.Cursor != "" {
				return fmt.Errorf("cache %s: invalid cursor state %q", c.Name, cursor)
			}
			cursors[cursor] = c.Name
		}
	}
	for _, s := range d.States {
		if (d.Version == ModelContextVersion || d.Version == MTPVersion || d.Version == BlockDraftVersion) && s.Cursor != "" {
			return fmt.Errorf("version %d forbids cursor references: %s", d.Version, s.Name)
		}
		if components[s.Name] == "" && cursors[s.Name] == "" {
			return fmt.Errorf("unbound state %q", s.Name)
		}
		if components[s.Name] != "" && s.Init != "zero" {
			return fmt.Errorf("state %s: invalid component init %q", s.Name, s.Init)
		}
	}
	for _, c := range d.Caches {
		if c.Kind == "recurrent" {
			conv, recurrent := states[c.Conv], states[c.Recurrent]
			if conv.HistoryAxis != nil || recurrent.HistoryAxis != nil || conv.Cursor != "" || recurrent.Cursor != "" {
				return fmt.Errorf("cache %s: unexpected recurrent history", c.Name)
			}
			if !cacheFloat(conv.DType) || len(conv.Shape) != 3 || conv.Shape[0] != 1 {
				return fmt.Errorf("cache %s: invalid convolution geometry", c.Name)
			}
			if recurrent.DType != "F32" || len(recurrent.Shape) != 4 || recurrent.Shape[0] != 1 {
				return fmt.Errorf("cache %s: invalid recurrence geometry", c.Name)
			}
			continue
		}
		key, value := states[c.Key], states[c.Value]
		for _, s := range []State{key, value} {
			if !cacheFloat(s.DType) || len(s.Shape) != 4 || s.Shape[0] != 1 || s.HistoryAxis == nil || *s.HistoryAxis != 2 || s.Shape[2] != d.ContextLength {
				return fmt.Errorf("cache %s: invalid history geometry %s", c.Name, s.Name)
			}
			if c.Kind == "kv" && s.Cursor != "" {
				return fmt.Errorf("cache %s: unexpected cursor", c.Name)
			}
		}
		if key.DType != value.DType || !slices.Equal(key.Shape[:3], value.Shape[:3]) {
			return fmt.Errorf("cache %s: incompatible paired geometry/dtype", c.Name)
		}
	}
	return nil
}

func (d Descriptor) validateStates() (map[string]State, error) {
	if len(d.States) > 2048 {
		return nil, fmt.Errorf("state binding count limit")
	}
	states := map[string]State{}
	for _, s := range d.States {
		if !validName(s.Name) || states[s.Name].Name != "" {
			return nil, fmt.Errorf("invalid/duplicate state name %q", s.Name)
		}
		if s.DType != "BF16" && s.DType != "F16" && s.DType != "F32" && s.DType != "I32" {
			return nil, fmt.Errorf("state %s: unsupported dtype %q", s.Name, s.DType)
		}
		if _, err := tensorSize(s.Shape, s.DType); err != nil {
			return nil, fmt.Errorf("state %s: %w", s.Name, err)
		}
		if s.HistoryAxis != nil && (*s.HistoryAxis < 0 || *s.HistoryAxis >= len(s.Shape) || s.Shape[*s.HistoryAxis] != d.ContextLength) {
			return nil, fmt.Errorf("invalid history axis %s", s.Name)
		}
		states[s.Name] = s
	}
	return states, d.validateCaches(states)
}

func cacheFloat(dtype string) bool { return dtype == "BF16" || dtype == "F16" || dtype == "F32" }
