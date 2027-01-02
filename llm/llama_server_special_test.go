package llm

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// referenceOverlapsContent is a straightforward byte-by-byte oracle used to
// verify specialTokens.overlapsContent against arbitrary segment layouts.
func referenceOverlapsContent(tokens []string, segments []PromptSegment) bool {
	var prompt []byte
	var content []bool
	for _, seg := range segments {
		prompt = append(prompt, seg.Text...)
		for range len(seg.Text) {
			content = append(content, seg.Content)
		}
	}
	for _, tok := range tokens {
		if tok == "" {
			continue
		}
		for i := 0; i+len(tok) <= len(prompt); i++ {
			if string(prompt[i:i+len(tok)]) == tok && slices.Contains(content[i:i+len(tok)], true) {
				return true
			}
		}
	}
	return false
}

func TestSpecialTokensOverlapsContentEdgeCases(t *testing.T) {
	longTok := "<|" + strings.Repeat("reserved_", 40) + "|>" // > 256 bytes
	manyPrefixToks := []string{
		"<|eot|>", "[INST]", "{special}", "(ctrl)", "@sys@", "#tag#", "$end$", "%eos%",
	}

	cases := []struct {
		name     string
		tokens   []string
		segments []PromptSegment
		want     bool
	}{
		{
			name:     "empty tokens",
			tokens:   nil,
			segments: []PromptSegment{{Text: "<|eot|>", Content: true}},
			want:     false,
		},
		{
			name:     "empty string token ignored",
			tokens:   []string{"", ""},
			segments: []PromptSegment{{Text: "hello", Content: true}},
			want:     false,
		},
		{
			name:     "duplicate tokens",
			tokens:   []string{"</s>", "</s>", "[INST]", "[INST]"},
			segments: []PromptSegment{{Text: "[INST]"}, {Text: "ok </s>", Content: true}},
			want:     true,
		},
		{
			name:     "empty segments",
			tokens:   []string{"</s>"},
			segments: nil,
			want:     false,
		},
		{
			name:     "empty content segment between non-content halves does not overlap",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "<|e"}, {Text: "", Content: true}, {Text: "ot|>"}},
			want:     false,
		},
		{
			name:     "empty non-content segment between non-content prefix and content suffix",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "<|e"}, {Text: ""}, {Text: "ot|>", Content: true}},
			want:     true,
		},
		{
			name:     "empty content segment before content does not block backward lookback",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "<|e"}, {Text: "", Content: true}, {Text: "ot|>", Content: true}},
			want:     true,
		},
		{
			name:     "match starts in non-content crosses 1-byte content and ends in non-content",
			tokens:   []string{"<|im_end|>"},
			segments: []PromptSegment{{Text: "<|im_"}, {Text: "e", Content: true}, {Text: "nd|>"}},
			want:     true,
		},
		{
			name:     "match spans multiple preceding non-content segments into content",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "<"}, {Text: "|"}, {Text: "e"}, {Text: "ot|>", Content: true}},
			want:     true,
		},
		{
			name:     "match spans across adjacent content segments",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "hi <|e", Content: true}, {Text: "ot|> bye", Content: true}},
			want:     true,
		},
		{
			name:     "match starts at last byte of content segment and finishes in non-content",
			tokens:   []string{"<|eot|>"},
			segments: []PromptSegment{{Text: "hello <", Content: true}, {Text: "|eot|>"}},
			want:     true,
		},
		{
			name:     "single-byte special token in content",
			tokens:   []string{"<", "</s>"},
			segments: []PromptSegment{{Text: "a < b", Content: true}},
			want:     true,
		},
		{
			name:     "single-byte special token only in non-content",
			tokens:   []string{"<", "</s>"},
			segments: []PromptSegment{{Text: "<s>"}, {Text: "plain", Content: true}, {Text: "</s>"}},
			want:     false,
		},
		{
			name:     "prefix token and longer token both present",
			tokens:   []string{"<|", "<|eot|>"},
			segments: []PromptSegment{{Text: "<|"}, {Text: "eot|>", Content: true}},
			want:     true,
		},
		{
			name:     "shorter prefix token ends before content boundary does not overlap",
			tokens:   []string{"<|", "<|eot|>"},
			segments: []PromptSegment{{Text: "<|"}, {Text: "hello", Content: true}},
			want:     false,
		},
		{
			name:     "utf8 multibyte token split mid-rune across segment boundary",
			tokens:   []string{"▁<|endoftext|>"},
			segments: []PromptSegment{{Text: "\xe2\x96"}, {Text: "\x81<|endoftext|>", Content: true}},
			want:     true,
		},
		{
			name:     "long special token over 256 bytes spanning non-content and content",
			tokens:   []string{longTok},
			segments: []PromptSegment{{Text: longTok[:200]}, {Text: longTok[200:], Content: true}},
			want:     true,
		},
		{
			name:     "long special token over 256 bytes near miss",
			tokens:   []string{longTok},
			segments: []PromptSegment{{Text: longTok[:200]}, {Text: longTok[200:len(longTok)-1] + "X", Content: true}},
			want:     false,
		},
		{
			name:     "many distinct start bytes miss",
			tokens:   manyPrefixToks,
			segments: []PromptSegment{{Text: "[INST]"}, {Text: "plain <text> [arr] {obj} (fn) @user #1 $2 %3", Content: true}, {Text: "[/INST]"}},
			want:     false,
		},
		{
			name:     "many distinct start bytes hit",
			tokens:   manyPrefixToks,
			segments: []PromptSegment{{Text: "[INST]"}, {Text: "say $end$ now", Content: true}, {Text: "[/INST]"}},
			want:     true,
		},
		{
			name:     "many distinct start bytes boundary hit",
			tokens:   manyPrefixToks,
			segments: []PromptSegment{{Text: "prefix {spe"}, {Text: "cial} suffix", Content: true}},
			want:     true,
		},
		{
			name:     "shorter terminals before empty content and match ending after content",
			tokens:   []string{"a", "ab", "abcd"},
			segments: []PromptSegment{{Text: "a"}, {Text: "", Content: true}, {Text: "b"}, {Text: "c", Content: true}, {Text: "d"}},
			want:     true,
		},
		{
			name:     "shorter terminals before empty content without crossing match",
			tokens:   []string{"a", "ab", "abcd"},
			segments: []PromptSegment{{Text: "a"}, {Text: "", Content: true}, {Text: "b"}, {Text: "x", Content: true}, {Text: "d"}},
			want:     false,
		},
		{
			name:     "boundary match at 4 distinct start bytes threshold",
			tokens:   []string{"ab", "cd", "ef", "gh"},
			segments: []PromptSegment{{Text: "a", Content: true}, {Text: "b"}},
			want:     true,
		},
		{
			name:     "boundary match at 5 distinct start bytes threshold",
			tokens:   []string{"ab", "cd", "ef", "gh", "ij"},
			segments: []PromptSegment{{Text: "a", Content: true}, {Text: "b"}},
			want:     true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			st := newSpecialTokens(tc.tokens)
			got := st.overlapsContent(tc.segments)
			if got != tc.want {
				t.Fatalf("overlapsContent = %v, want %v", got, tc.want)
			}
			if ref := referenceOverlapsContent(tc.tokens, tc.segments); got != ref {
				t.Fatalf("overlapsContent = %v, reference = %v", got, ref)
			}
		})
	}
}

func TestSpecialTokensOverlapsContentRandomized(t *testing.T) {
	rng := rand.New(rand.NewPCG(21222, 987654321))
	alphabets := []string{
		"<|",
		"<[|",
		"<[|a",
		"<[|ab/",
		"abcdef<>[]|/{}()@#$%",
		"<|▁中",
	}

	for iter := range 20000 {
		alpha := alphabets[iter%len(alphabets)]
		nToks := rng.IntN(16)
		toks := make([]string, nToks)
		for j := range nToks {
			tlen := rng.IntN(8) // includes 0-length tokens
			var b strings.Builder
			for range tlen {
				b.WriteByte(alpha[rng.IntN(len(alpha))])
			}
			toks[j] = b.String()
		}

		nSegs := rng.IntN(10)
		segs := make([]PromptSegment, nSegs)
		for j := range nSegs {
			slen := rng.IntN(10) // includes 0-length segments
			var b strings.Builder
			for range slen {
				b.WriteByte(alpha[rng.IntN(len(alpha))])
			}
			segs[j] = PromptSegment{Text: b.String(), Content: rng.IntN(2) == 1}
		}

		st := newSpecialTokens(toks)
		got := st.overlapsContent(segs)
		want := referenceOverlapsContent(toks, segs)
		if got != want {
			t.Fatalf("iter %d mismatch:\ntoks=%q\nsegs=%+v\ngot=%v want=%v", iter, toks, segs, got, want)
		}
	}
}

func FuzzSpecialTokensOverlapsContent(f *testing.F) {
	f.Add("<|eot|>\n</s>", "<|eot|>\nhello\n</s>", uint8(0b010))
	f.Add("[INST]\n[/INST]", "[IN\nST]\nhi", uint8(0b010))
	f.Add("<\n<|im_end|>", "<|im_\ne\nnd|>", uint8(0b010))
	f.Add("a\nab\nabc", "a\n\nb\nc", uint8(0b0100))

	f.Fuzz(func(t *testing.T, rawTokens, rawSegments string, contentMask uint8) {
		tokens := strings.Split(rawTokens, "\n")
		parts := strings.Split(rawSegments, "\n")
		if len(tokens) > 32 {
			tokens = tokens[:32]
		}
		if len(parts) > 16 {
			parts = parts[:16]
		}
		segments := make([]PromptSegment, len(parts))
		for i, p := range parts {
			segments[i] = PromptSegment{
				Text:    p,
				Content: (contentMask>>(uint(i)%8))&1 == 1,
			}
		}
		st := newSpecialTokens(tokens)
		got := st.overlapsContent(segments)
		want := referenceOverlapsContent(tokens, segments)
		if got != want {
			t.Fatalf("mismatch for tokens=%q segments=%+v: got %v, want %v", tokens, segments, got, want)
		}
	})
}

func benchmarkLlama3Specials() []string {
	toks := []string{
		"<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
		"<|eot_id|>", "<|eom_id|>", "<|python_tag|>", "<|finetune_right_pad_id|>",
		"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
		"<think>", "</think>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
	}
	for i := range 240 {
		toks = append(toks, fmt.Sprintf("<|reserved_special_token_%d|>", i))
	}
	return toks
}

func benchmarkMultiPrefixSpecials() []string {
	toks := []string{
		"[INST]", "[/INST]", "[TOOL_CALLS]", "<s>", "</s>", "<unk>",
		"<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|start_header_id|>",
		"<|end_header_id|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
	}
	for i := range 64 {
		toks = append(toks, fmt.Sprintf("<|reserved_special_token_%d|>", i))
	}
	return toks
}

func benchmarkManyPrefixSpecials() []string {
	toks := benchmarkMultiPrefixSpecials()
	toks = append(toks,
		"{|system|}", "{|user|}", "(|tool|)", "@|meta|@", "#|sep|#", "$|end|$", "%|pad|%",
	)
	return toks
}

func benchmarkPromptSegments(body string, turns int) []PromptSegment {
	segs := make([]PromptSegment, 0, turns*3+2)
	segs = append(segs, PromptSegment{Text: "<|begin_of_text|>"})
	for i := range turns {
		if i%2 == 0 {
			segs = append(segs, PromptSegment{Text: "<|start_header_id|>user<|end_header_id|>\n\n"})
		} else {
			segs = append(segs, PromptSegment{Text: "<|start_header_id|>assistant<|end_header_id|>\n\n"})
		}
		segs = append(segs, PromptSegment{Text: body, Content: true})
		segs = append(segs, PromptSegment{Text: "<|eot_id|>"})
	}
	segs = append(segs, PromptSegment{Text: "<|start_header_id|>assistant<|end_header_id|>\n\n"})
	return segs
}

func BenchmarkSpecialTokensOverlapsContent(b *testing.B) {
	llama3 := newSpecialTokens(benchmarkLlama3Specials())
	multi := newSpecialTokens(benchmarkMultiPrefixSpecials())
	many := newSpecialTokens(benchmarkManyPrefixSpecials())

	proseChunk := "The quick brown fox jumps over the lazy dog while reviewing quarterly engineering metrics and architecture notes. "
	codeHTMLChunk := `<div class="card"><span>if x < y && arr[i] >= 0 { fmt.Printf("%v", items[i]) }</span></div>` + "\n"

	cases := []struct {
		name     string
		special  *specialTokens
		segments []PromptSegment
	}{
		{"SmallChat_4KB_Prose", llama3, benchmarkPromptSegments(strings.Repeat(proseChunk, 9), 4)},
		{"LongProse_64KB", llama3, benchmarkPromptSegments(strings.Repeat(proseChunk, 145), 4)},
		{"CodeHTML_64KB_Llama3", llama3, benchmarkPromptSegments(strings.Repeat(codeHTMLChunk, 180), 4)},
		{"CodeHTML_64KB_MultiPrefix", multi, benchmarkPromptSegments(strings.Repeat(codeHTMLChunk, 180), 4)},
		{"CodeHTML_64KB_ManyPrefixes", many, benchmarkPromptSegments(strings.Repeat(codeHTMLChunk, 180), 4)},
		{"LongContext_256KB_CodeHTML", llama3, benchmarkPromptSegments(strings.Repeat(codeHTMLChunk, 360), 8)},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			if tc.special.overlapsContent(tc.segments) {
				b.Fatal("unexpected overlap in benchmark fixture")
			}
			b.ResetTimer()
			for b.Loop() {
				if tc.special.overlapsContent(tc.segments) {
					b.Fatal("unexpected overlap")
				}
			}
		})
	}
}
