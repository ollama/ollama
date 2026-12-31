package toolargs

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestUnmarshal(t *testing.T) {
	t.Run("preserves number precision", func(t *testing.T) {
		var got any
		err := Unmarshal([]byte(`{"id":9007199254740993,"ratio":1.0,"huge":1e999,"items":[1,1.234567890123456789]}  `+"\n\t\r"), &got)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		obj := got.(map[string]any)
		if obj["id"] != json.Number("9007199254740993") {
			t.Errorf("id = %#v (%T)", obj["id"], obj["id"])
		}
		if obj["ratio"] != json.Number("1.0") {
			t.Errorf("ratio = %#v (%T)", obj["ratio"], obj["ratio"])
		}
		if obj["huge"] != json.Number("1e999") {
			t.Errorf("huge = %#v (%T)", obj["huge"], obj["huge"])
		}
		items := obj["items"].([]any)
		if items[1] != json.Number("1.234567890123456789") {
			t.Errorf("items[1] = %#v (%T)", items[1], items[1])
		}
	})

	t.Run("handles large payloads", func(t *testing.T) {
		payload := `{"big":"` + strings.Repeat("a", 100000) + `","id":9007199254740993}`
		var got any
		if err := Unmarshal([]byte(payload+" \n"), &got); err != nil {
			t.Fatalf("unexpected error on large valid payload: %v", err)
		}
		if err := Unmarshal([]byte(payload+" true"), &got); err == nil {
			t.Fatal("expected error for trailing token after large payload")
		}
	})

	t.Run("rejects empty and trailing data", func(t *testing.T) {
		for _, input := range []string{
			"",
			"   ",
			"123 true",
			"123true",
			`{"a":1} {}`,
			"123\x00",
			"{\"a\":1}\f",
			`"a""b"`,
		} {
			var got any
			if err := Unmarshal([]byte(input), &got); err == nil {
				t.Errorf("Unmarshal(%q) unexpectedly succeeded: %#v", input, got)
			}
		}
	})
}
