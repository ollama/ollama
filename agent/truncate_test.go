package agent

import (
	"strings"
	"testing"
)

func TestTruncateRuneBoundaries(t *testing.T) {
	const input = "🥝é一二三四五六🌱"
	for _, tt := range []struct {
		name string
		text string
		cfg  TruncateConfig
		want string
	}{
		{"exact fit", input, TruncateConfig{MaxRunes: 9}, input},
		{"prefix", input, TruncateConfig{MaxRunes: 2, Label: "page"},
			"🥝é" + TruncMarker("page", 2, 0, 7, false, "")},
		{"both ends", input, TruncateConfig{MaxRunes: 4, HeadTail: true, HeadPct: 75},
			"🥝é一" + TruncMarker("", 3, 1, 5, true, "") + "🌱"},
		{"tail only", input, TruncateConfig{MaxRunes: 2, HeadTail: true},
			TruncMarker("", 0, 2, 7, true, "") + "六🌱"},
		{"omitted", input, TruncateConfig{FullOmissionPrefix: "[page", Hint: "Retry"},
			"[page omitted ~3 tokens. Retry.]"},
		{"invalid UTF-8", "\xff\xfeabc\xef\xbb", TruncateConfig{MaxRunes: 4, HeadTail: true, HeadPct: 50},
			"\uFFFD\uFFFD" + TruncMarker("", 2, 2, 3, true, "") + "\uFFFD\uFFFD"},
		{"invalid UTF-8 within limit", "\xffé", TruncateConfig{MaxRunes: 2}, "\xffé"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := Truncate(tt.text, tt.cfg); got != tt.want {
				t.Fatalf("Truncate() = %q, want %q", got, tt.want)
			}
		})
	}
}

func BenchmarkTruncateToolResult(b *testing.B) {
	large := strings.Repeat("x", 8<<20)
	for _, tt := range []struct {
		name    string
		content string
		limit   int
	}{
		{"fits", large[:maxToolResultRunes], maxToolResultRunes},
		{"clipped", large, maxToolResultRunes},
		{"omitted", large, 0},
	} {
		b.Run(tt.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				truncateToolResultContentTo(tt.content, tt.limit)
			}
		})
	}
}
