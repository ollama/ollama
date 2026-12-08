package mlxrunner

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// wordTokenizer returns a tokenizer whose token i decodes to words[i]. Each
// byte is stored as the rune of the same value, which byte-level BPE decodes
// back to that byte.
func wordTokenizer(t fatalTester, words []string) *tokenizer.Tokenizer {
	vocab := make(map[string]int32, len(words))
	for i, w := range words {
		var runes []rune
		for _, b := range []byte(w) {
			runes = append(runes, rune(b))
		}
		vocab[string(runes)] = int32(i)
	}
	return loadTestTokenizer(t, vocab, nil)
}

func sampledTokens(ids ...int32) []sampler.Result {
	results := make([]sampler.Result, len(ids))
	for i, id := range ids {
		results[i] = sampler.Result{Token: mlx.FromValues([]int32{id}, 1), Logprob: mlx.FromValues([]float32{-1}, 1, 1)}
	}
	return results
}

func TestDetokenizerStops(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, tc := range []struct {
			name    string
			stops   []string
			chunks  []string
			want    string
			stopped bool
		}{
			{name: "no stops", chunks: []string{"a", "b"}, want: "ab"},
			{name: "empty stop ignored", stops: []string{""}, chunks: []string{"a", "b"}, want: "ab"},
			{name: "within one chunk", stops: []string{"5"}, chunks: []string{"1, 2, ", "3, 4, 5, 6"}, want: "1, 2, 3, 4, ", stopped: true},
			{name: "split across chunks", stops: []string{"END"}, chunks: []string{"ok E", "N", "D more"}, want: "ok ", stopped: true},
			{name: "near miss released", stops: []string{"END"}, chunks: []string{"ok EN", "ough"}, want: "ok ENough"},
			{name: "earliest of several", stops: []string{"world", "lo w"}, chunks: []string{"hello", " world"}, want: "hel", stopped: true},
			{name: "repeated prefix", stops: []string{"aab"}, chunks: []string{"a", "a", "a", "b"}, want: "a", stopped: true},
			{name: "stop in a split rune", stops: []string{"é!"}, chunks: []string{"caf", "\xc3", "\xa9", "!"}, want: "caf", stopped: true},
		} {
			words := slices.Compact(slices.Sorted(slices.Values(tc.chunks)))
			d := detokenizer{tokenizer: wordTokenizer(t, words), stops: tc.stops}
			var got strings.Builder
			stopped := false
			for _, c := range tc.chunks {
				var out CompletionResponse
				out, stopped = d.detokenize(sampledTokens(int32(slices.Index(words, c)))[0])
				got.WriteString(out.Content)
				if stopped {
					break
				}
			}
			got.WriteString(d.flush().Content)
			if got.String() != tc.want || stopped != tc.stopped {
				t.Errorf("%s: got %q stopped=%t, want %q stopped=%t", tc.name, got.String(), stopped, tc.want, tc.stopped)
			}
		}

		// A held token's logprob waits for its text, and a token that is part
		// of the stop has none. The last count is the final flush.
		for _, tc := range []struct {
			stop  string
			words []string
			ids   []int32
			want  []int
		}{
			{stop: "STOP", words: []string{"a", "S", "x"}, ids: []int32{0, 1, 2}, want: []int{1, 0, 2, 0}},
			{stop: "User:", words: []string{"U", "ser:"}, ids: []int32{0, 0, 1}, want: []int{0, 1, 0, 0}},
			{stop: "STOP", words: []string{"a", "S"}, ids: []int32{0, 1}, want: []int{1, 0, 1}},
			// "ab" goes out as "a" with its logprob while "b", which may begin
			// the stop, waits.
			{stop: "bc", words: []string{"ab", "x"}, ids: []int32{0, 1}, want: []int{1, 1, 0}},
			{stop: "bc", words: []string{"ab", "c"}, ids: []int32{0, 1}, want: []int{1, 0, 0}},
			// Each "a" past two goes out alone while the last two wait.
			{stop: "aab", words: []string{"a", "x"}, ids: []int32{0, 0, 0, 0, 1}, want: []int{0, 0, 1, 1, 3, 0}},
		} {
			d := detokenizer{tokenizer: wordTokenizer(t, tc.words), stops: []string{tc.stop}, wantLogprobs: true}
			var counts []int
			for _, res := range sampledTokens(tc.ids...) {
				out, _ := d.detokenize(res)
				counts = append(counts, len(out.Logprobs))
			}
			counts = append(counts, len(d.flush().Logprobs))
			if !slices.Equal(counts, tc.want) {
				t.Errorf("stop %q: logprobs per step = %v, want %v", tc.stop, counts, tc.want)
			}
		}

		// A near miss releases everything it held.
		d := detokenizer{tokenizer: wordTokenizer(t, []string{"EN", "ough"}), stops: []string{"END"}, wantLogprobs: true}
		for _, res := range sampledTokens(0, 1) {
			d.detokenize(res)
		}
		if d.held.Len() != 0 || len(d.logprobs) != 0 || len(d.starts) != 0 {
			t.Errorf("after a near miss: held %q, %d logprobs, %d starts", d.held.String(), len(d.logprobs), len(d.starts))
		}
	})
}

// TestGenerationOutputStops runs one decode step through the runner's output
// with the digit tokenizer, whose token n decodes to "n" and whose EOS is 7.
func TestGenerationOutputStops(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		r := &Runner{Tokenizer: newTestTokenizer(t, []int32{7})}
		for _, tc := range []struct {
			name        string
			stop        string
			limit       int
			ids         []int32
			want        string
			reason      int
			generated   int
			document    bool
			constrained bool
		}{
			{name: "stop", stop: "34", limit: 10, ids: []int32{1, 2, 3, 4, 5, 6}, want: "12", reason: 0, generated: 4},
			{name: "stop before EOS", stop: "23", limit: 10, ids: []int32{1, 2, 3, 4, 7, 5}, want: "1", reason: 0, generated: 3},
			{name: "stop on the limit token", stop: "34", limit: 4, ids: []int32{1, 2, 3, 4, 5}, want: "12", reason: 0, generated: 4},
			{name: "partial flushed at EOS", stop: "45", limit: 10, ids: []int32{1, 2, 3, 4, 7}, want: "1234", reason: 0, generated: 4, constrained: true},
			// Document output is built from token ids after generation, so stops don't apply.
			{name: "document ignores stops", stop: "34", limit: 6, ids: []int32{1, 2, 3, 4, 5, 6}, want: "", reason: 1, generated: 6, document: true},
		} {
			opts := api.Options{NumPredict: tc.limit, Stop: []string{tc.stop}}
			req := request{CompletionRequest: CompletionRequest{Options: opts, JSONDocument: tc.document}, SamplerOpts: sampler.Options{Logprobs: true}}
			o := newGenerationOutput(r, req, &cacheSession{}, 0)
			o.final.ConstrainedToolCalls = tc.constrained
			responses, done := o.consume(sampledTokens(tc.ids...))
			var got strings.Builder
			logprobs := 0
			for _, resp := range responses {
				if resp.ConstrainedToolCalls != tc.constrained {
					t.Errorf("%s: constrained tool calls = %t, want %t", tc.name, resp.ConstrainedToolCalls, tc.constrained)
				}
				got.WriteString(resp.Content)
				logprobs += len(resp.Logprobs)
			}
			final := o.finish()
			// Each digit token is one byte, so each sent byte carries one logprob.
			if !done || got.String() != tc.want || logprobs != len(tc.want) || final.DoneReason != tc.reason || final.EvalCount != tc.generated {
				t.Errorf("%s: got %q done=%t logprobs=%d reason=%d eval=%d, want %q reason=%d eval=%d",
					tc.name, got.String(), done, logprobs, final.DoneReason, final.EvalCount, tc.want, tc.reason, tc.generated)
			}
		}
	})
}

// TestRunMTPDecodeStopInsideDraft runs the speculative decoder into a stop
// that completes inside a verified draft run.
func TestRunMTPDecodeStopInsideDraft(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		// The chain never reaches EOS. 2 and 3 decode as plain forwards, then
		// one round verifies the drafts 4, 5, 6, 1; the stop "45" ends at 5.
		predict := map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1}
		r := mtpTestRunner(t, predict, []int32{7}, sampler.Options{})
		caches, _ := newMTPTestCaches(1)
		r.cache.caches = caches
		r.spec = newSpeculation(r, pipelineSlot, &fakeMTPDraft{predict: predict}, caches[:1], caches[1:])
		session, ch := newMTPTestSession(caches)
		req := request{
			Responses:         ch,
			Tokens:            []int32{0},
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 20, Stop: []string{"45"}}},
		}
		d := testDecoder(t, r, req, caches, []int32{1}, 1)
		if err := driveTestDecoder(context.Background(), r, req, session, d, 0); err != nil {
			t.Fatalf("decode: %v", err)
		}
		content, final := collectResponses(ch)
		if content != "23" || !final.Done || final.DoneReason != 0 || final.EvalCount != 4 {
			t.Fatalf("got %q done=%t reason=%d eval=%d, want %q done=true reason=0 eval=4",
				content, final.Done, final.DoneReason, final.EvalCount, "23")
		}
		// Drafts accepted past the stop are in the caches, so they stay recorded.
		if len(session.outputs) < 5 || !slices.Equal(session.outputs[:5], []int32{2, 3, 4, 5, 6}) {
			t.Fatalf("session outputs = %v, want them to begin 2 3 4 5 6", session.outputs)
		}
	})
}
