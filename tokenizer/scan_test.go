package tokenizer

import (
	"encoding/json"
	"maps"
	"slices"
	"testing"
)

func FuzzScanModel(f *testing.F) {
	for _, s := range []string{
		`{"model": {"type": "BPE", "vocab": {"a": 0, "\u00e9\"": 1, "é": 2}, "merges": ["a b", "c d"]}, "added_tokens": []}`,
		`{"added_tokens": [{"id": 3, "content": "}]"}], "model": {"merges": [["a b", "c"], ["\\", "d"]], "vocab": {}}}`,
		`{"model": {"vocab": {"a": 1.5}}}`,
		`{"model": {"vocab": {"a": 01}}}`,
		`{"model": {"merges": [["a"]]}}`,
		`{"model": null}`,
		`{"model": {"vocab": {"a": 1}`,
		"{\"model\": {\"vocab\": {\"\xff\": 1}}}",
	} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var want struct {
			Model struct {
				Vocab  map[string]int32 `json:"vocab"`
				Merges [][]string       `json:"merges"`
			} `json:"model"`
		}
		rest, vocab, merges, err := scanModel(data)
		if err != nil || !json.Valid(rest) {
			return
		}
		if !json.Valid(data) {
			t.Fatal("scanning the vocabulary and merges hid invalid JSON")
		}
		if json.Unmarshal(data, &want) != nil {
			return
		}
		var got struct {
			Model map[string]json.RawMessage `json:"model"`
		}
		if json.Unmarshal(rest, &got) != nil || vocab == nil || merges == nil {
			return
		}
		if !maps.Equal(vocab, want.Model.Vocab) {
			t.Fatalf("vocab = %v, want %v", vocab, want.Model.Vocab)
		}
		if !slices.EqualFunc(merges, want.Model.Merges, func(a [2]string, b []string) bool { return slices.Equal(a[:], b) }) {
			t.Fatalf("merges = %q, want %q", merges, want.Model.Merges)
		}
	})
}

func TestScanModel(t *testing.T) {
	rest, vocab, merges, err := scanModel([]byte(`{"model": {"type": "BPE", "vocab": {"a": 0, "\u00e9\"": 1}, "merges": ["a b", ["c d", "\\"]]}, "x": [1, {"y": "]"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if want := `{"model": {"type": "BPE", "vocab": null, "merges": null}, "x": [1, {"y": "]"}]}`; string(rest) != want {
		t.Errorf("rest = %s, want %s", rest, want)
	}
	if want := map[string]int32{"a": 0, "é\"": 1}; !maps.Equal(vocab, want) {
		t.Errorf("vocab = %v, want %v", vocab, want)
	}
	if want := [][2]string{{"a", "b"}, {"c d", "\\"}}; !slices.Equal(merges, want) {
		t.Errorf("merges = %q, want %q", merges, want)
	}
	for _, s := range []string{
		`{"model": {"vocab": {"a": 1`,
		`{"model": {"vocab": {"a": 1.5}}}`,
		`{"model": {"vocab": {"a": 01}}}`,
		`{"model": {"vocab": {"a": -00}}}`,
		`{"model": {"vocab": {"a": "1"}}}`,
		`{"model": {"merges": [["a"]]}}`,
		`{"model": {"merges": [["a", "b", "c"]]}}`,
	} {
		if _, _, _, err := scanModel([]byte(s)); err == nil {
			t.Errorf("scanModel(%s) succeeded", s)
		}
	}
}
