package model

import (
	"encoding/json"
	"slices"
	"testing"
)

func TestThinkingDescriptor(t *testing.T) {
	for _, tt := range []struct {
		name, json string
		valid      bool
	}{
		{"toggle", `{"values":[false,true],"default":true}`, true},
		{"mixed", `{"values":[false,"medium","xhigh"],"default":"medium"}`, true},
		{"nonthinking", `{"values":[false],"default":false}`, true},
		{"unknown", `null`, false},
		{"empty", `{"values":[],"default":false}`, false},
		{"integer", `{"values":[75],"default":75}`, false},
		{"object", `{"values":[{}],"default":false}`, false},
		{"missing default", `{"values":[false,true]}`, false},
		{"unlisted default", `{"values":["high"],"default":"low"}`, false},
		{"duplicate", `{"values":[false,false],"default":false}`, false},
		{"empty name", `{"values":[""],"default":""}`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var thinking *Thinking
			if err := json.Unmarshal([]byte(tt.json), &thinking); err != nil {
				t.Fatal(err)
			}
			if got := thinking.Valid(); got != tt.valid {
				t.Fatalf("Valid() = %v, want %v", got, tt.valid)
			}
			if tt.valid {
				encoded, err := json.Marshal(*thinking)
				if err != nil {
					t.Fatal(err)
				}
				if string(encoded) != tt.json {
					t.Fatalf("JSON = %s, want %s", encoded, tt.json)
				}
				clone := thinking.Clone()
				clone.Values[0] = "changed"
				if thinking.Values[0] == "changed" {
					t.Fatal("clone shares values")
				}
			}
		})
	}
}

// A model's disabled level names must each be one of its levels, advertised
// beside false, and Clone copies them.
func TestThinkingDisabled(t *testing.T) {
	for _, tt := range []struct {
		name     string
		thinking Thinking
		valid    bool
	}{
		{"names beside false", Thinking{Values: []any{false, "off", "none", "high"}, Default: "high", Disabled: []string{"off", "none"}}, true},
		{"name not advertised", Thinking{Values: []any{false, "off", "high"}, Default: "high", Disabled: []string{"off", "none"}}, false},
		{"names without false", Thinking{Values: []any{"off", "high"}, Default: "high", Disabled: []string{"off"}}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.thinking.Valid(); got != tt.valid {
				t.Fatalf("Valid() = %v, want %v", got, tt.valid)
			}
			clone := tt.thinking.Clone()
			if !slices.Equal(clone.Disabled, tt.thinking.Disabled) {
				t.Fatalf("Clone().Disabled = %v, want %v", clone.Disabled, tt.thinking.Disabled)
			}
			clone.Disabled[0] = "changed"
			if tt.thinking.Disabled[0] == "changed" {
				t.Fatal("clone shares disabled names")
			}
		})
	}
}

func TestThinkValueJSON(t *testing.T) {
	for _, tt := range []struct {
		name  string
		value any
		want  string
	}{
		{"false", &ThinkValue{Value: false}, `false`},
		{"true", &ThinkValue{Value: true}, `true`},
		{"level", &ThinkValue{Value: "xhigh"}, `"xhigh"`},
		{"unset", &ThinkValue{}, `null`},
		{"nil pointer", (*ThinkValue)(nil), `null`},
		{"false by value", ThinkValue{Value: false}, `false`},
		{"true by value", ThinkValue{Value: true}, `true`},
		{"level by value", ThinkValue{Value: "xhigh"}, `"xhigh"`},
		{"unset by value", ThinkValue{}, `null`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := json.Marshal(tt.value)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tt.want {
				t.Fatalf("JSON = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestThinkValueAccessors(t *testing.T) {
	for _, tt := range []struct {
		name                        string
		value                       *ThinkValue
		valid, isBool, isString, on bool
		level                       string
	}{
		{"nil", nil, true, false, false, false, ""},
		{"unset", &ThinkValue{}, true, false, false, false, ""},
		{"off", &ThinkValue{Value: false}, true, true, false, false, ""},
		{"on", &ThinkValue{Value: true}, true, true, false, true, "medium"},
		{"named", &ThinkValue{Value: "xhigh"}, true, false, true, true, "xhigh"},
		{"empty name", &ThinkValue{Value: ""}, true, false, true, true, ""},
		{"integer", &ThinkValue{Value: 75}, false, false, false, false, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.value.IsValid() != tt.valid || tt.value.IsBool() != tt.isBool || tt.value.IsString() != tt.isString || tt.value.Bool() != tt.on || tt.value.String() != tt.level {
				t.Fatalf("unexpected accessors for %#v", tt.value)
			}
		})
	}
}

func TestThinkingSupports(t *testing.T) {
	thinking := &Thinking{Values: []any{false, true, "medium", "xhigh"}, Default: true}
	for _, tt := range []struct {
		name  string
		value any
		want  bool
	}{
		{"off", false, true},
		{"on", true, true},
		{"named medium", "medium", true},
		{"named xhigh", "xhigh", true},
		{"unknown", "future", false},
		{"string is not boolean", "false", false},
		{"case is exact", "XHIGH", false},
		{"whitespace is exact", " medium ", false},
		{"nil", nil, false},
		{"number", 75, false},
		{"array", []any{false}, false},
		{"object", map[string]any{"value": false}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := thinking.Supports(tt.value); got != tt.want {
				t.Fatalf("Supports(%#v) = %v, want %v", tt.value, got, tt.want)
			}
		})
	}
	var unknown *Thinking
	if unknown.Supports(false) {
		t.Fatal("unknown metadata must not advertise controls")
	}
}
