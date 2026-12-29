package readline

import (
	"strings"
	"testing"
)

func TestBufferString(t *testing.T) {
	buf, err := NewBuffer(&Prompt{})
	if err != nil {
		t.Fatal(err)
	}
	const input = "a界🙂e\u0301"
	buf.Buf.Add([]rune(input)...)

	if got := buf.String(); got != input {
		t.Errorf("String() = %q, want %q", got, input)
	}
	if got := buf.StringN(2); got != "🙂e\u0301" {
		t.Errorf("StringN(2) = %q, want %q", got, "🙂e\u0301")
	}
	if got := buf.StringNM(1, 3); got != "界🙂" {
		t.Errorf("StringNM(1, 3) = %q, want %q", got, "界🙂")
	}
	if got := buf.StringNM(3, 2); got != "" {
		t.Errorf("StringNM(3, 2) = %q, want empty string", got)
	}
}

func BenchmarkBufferString(b *testing.B) {
	buf, err := NewBuffer(&Prompt{})
	if err != nil {
		b.Fatal(err)
	}
	buf.Buf.Add([]rune(strings.Repeat("a", 8192))...)
	b.ReportAllocs()
	for b.Loop() {
		_ = buf.String()
	}
}
