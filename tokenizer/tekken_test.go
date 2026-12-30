package tokenizer

import (
	"encoding/base64"
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// tekkenFixture builds a tekken.json with three special tokens, the 256 byte
// ranks and the merges he, ll, hell and hello. Rank 260 lies past
// default_vocab_size.
func tekkenFixture(t *testing.T) []byte {
	t.Helper()
	type entry struct {
		Rank       int    `json:"rank"`
		TokenBytes string `json:"token_bytes"`
	}
	var vocab []entry
	for b := range 256 {
		vocab = append(vocab, entry{b, base64.StdEncoding.EncodeToString([]byte{byte(b)})})
	}
	for i, s := range []string{"he", "ll", "hell", "hello", "unused"} {
		vocab = append(vocab, entry{256 + i, base64.StdEncoding.EncodeToString([]byte(s))})
	}
	data, err := json.Marshal(map[string]any{
		"config": map[string]any{
			"pattern":                    `[^\s]+|\s+`,
			"num_vocab_tokens":           264,
			"default_vocab_size":         263,
			"default_num_special_tokens": 3,
		},
		"vocab": vocab,
		"special_tokens": []map[string]any{
			{"rank": 0, "token_str": "<unk>"},
			{"rank": 1, "token_str": "<s>"},
			{"rank": 2, "token_str": "</s>"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestTekken(t *testing.T) {
	tok, err := LoadTekken(tekkenFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	// Rank r has ID 3 + r.
	cases := []struct {
		text string
		ids  []int32
	}{
		{"hello", []int32{3 + 259}},
		{strings.Repeat("hello", 32), slices.Repeat([]int32{3 + 259}, 32)},
		{"<s>\x00é</s>", []int32{1, 3, 3 + 0xc3, 3 + 0xa9, 2}},
		{"hell", []int32{3 + 258}},
		{"hel", []int32{3 + 256, 3 + 'l'}},
		{"hello hi", []int32{3 + 259, 3 + ' ', 3 + 'h', 3 + 'i'}},
		{"unused", []int32{3 + 'u', 3 + 'n', 3 + 'u', 3 + 's', 3 + 'e', 3 + 'd'}},
	}
	for _, c := range cases {
		if got := tok.Encode(c.text, false); !slices.Equal(got, c.ids) {
			t.Errorf("Encode(%q) = %v, want %v", c.text, got, c.ids)
		}
		if got := tok.Decode(c.ids); got != c.text {
			t.Errorf("Decode(%v) = %q, want %q", c.ids, got, c.text)
		}
	}
	if got := tok.Encode("hello", true); !slices.Equal(got, []int32{1, 3 + 259}) {
		t.Errorf("Encode with BOS = %v, want [1 %d]", got, 3+259)
	}
}

func TestTekkenVocabularyJSON(t *testing.T) {
	fixture := string(tekkenFixture(t))
	mixed := strings.NewReplacer(`"vocab"`, `"Vocab"`, `"rank"`, `"Rank"`, `"token_bytes"`, `"TOKEN_BYTES"`).Replace(fixture)
	mixed = strings.Replace(mixed, `"Vocab":[{`, `"Vocab":[{"extra":[1,{"text":"\n"}],`, 1)
	if _, err := LoadTekken([]byte(mixed)); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{
		`"rank":00`,
		`"rank":0,"token_str":"\q"`,
		`"rank":0,"extra":oops`,
		`"rank":0,"extra":[1,]`,
	} {
		data := strings.Replace(fixture, `"vocab":[{"rank":0`, `"vocab":[{`+field, 1)
		if _, err := LoadTekken([]byte(data)); err == nil {
			t.Errorf("accepted invalid vocabulary field %s", field)
		}
	}
}

func TestTekkenRejectsBadConfigs(t *testing.T) {
	edit := func(f func(map[string]any)) []byte {
		var src map[string]any
		if err := json.Unmarshal(tekkenFixture(t), &src); err != nil {
			t.Fatal(err)
		}
		f(src)
		data, err := json.Marshal(src)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	for name, data := range map[string][]byte{
		"no BOS": edit(func(src map[string]any) {
			src["special_tokens"] = []map[string]any{{"rank": 0, "token_str": "<unk>"}, {"rank": 2, "token_str": "</s>"}}
		}),
		"no EOS": edit(func(src map[string]any) {
			src["special_tokens"] = []map[string]any{{"rank": 0, "token_str": "<unk>"}, {"rank": 1, "token_str": "<s>"}}
		}),
		"huge special count": edit(func(src map[string]any) {
			cfg := src["config"].(map[string]any)
			cfg["default_num_special_tokens"] = 1 << 40
			cfg["default_vocab_size"] = 1<<40 + 260
		}),
	} {
		if _, err := LoadTekken(data); err == nil {
			t.Errorf("%s: loaded", name)
		}
	}
}
