package mlxrunner

import "testing"

func TestValidUTF8PrefixLen(t *testing.T) {
	for _, tc := range []struct {
		data string
		want int
	}{
		{"", 0},
		{"hello 世界", len("hello 世界")},
		{"\xe3\x81", 0},         // incomplete こ
		{"\xe3\x81\x93\xe3", 3}, // こ, then the first byte of ん
		{"a\xffb", 3},           // an invalid byte is complete
	} {
		if got := validUTF8PrefixLen([]byte(tc.data)); got != tc.want {
			t.Errorf("validUTF8PrefixLen(%q) = %d, want %d", tc.data, got, tc.want)
		}
	}
}
