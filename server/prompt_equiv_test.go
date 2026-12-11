package server

import (
	"context"
	"fmt"
	"math/bits"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/template"
)

// equivTokenize is a deterministic fake tokenizer: one token per 4 bytes.
func equivTokenize(calls *atomic.Int64) tokenizeFunc {
	return func(_ context.Context, s string) ([]int, error) {
		if calls != nil {
			calls.Add(1)
		}
		return make([]int, len(s)/4), nil
	}
}

func equivPromptModel(t testing.TB, projector bool) *Model {
	t.Helper()
	tmpl, err := template.Parse(`
{{- if .System }}{{ .System }} {{ end }}
{{- if .Prompt }}{{ .Prompt }} {{ end }}
{{- if .Response }}{{ .Response }} {{ end }}`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Template: tmpl}
	if projector {
		m.ProjectorPaths = []string{"vision"}
	}
	return m
}

// equivHistory builds n alternating user/assistant messages whose content is
// "m<i>:" followed by pad bytes, so each message is uniquely identifiable.
// Indexes in system are given the system role.
func equivHistory(n, pad int, system map[int]bool) []api.Message {
	msgs := make([]api.Message, n)
	for i := range msgs {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		if system[i] {
			role = "system"
		}
		msgs[i] = api.Message{Role: role, Content: fmt.Sprintf("m%d:%s", i, strings.Repeat("x", pad))}
	}
	return msgs
}

func equivMsgSig(msgs []api.Message) string {
	out := make([]string, len(msgs))
	for i, m := range msgs {
		id, _, _ := strings.Cut(m.Content, ":")
		out[i] = fmt.Sprintf("%s/%s/img%d", m.Role, id, len(m.Images))
	}
	return strings.Join(out, ",")
}

var equivMsgID = regexp.MustCompile(`m\d+:|SYS`)

func equivPromptSig(p string) string {
	return strings.Join(equivMsgID.FindAllString(p, -1), ",")
}

func TestChatPromptTruncationEquivalence(t *testing.T) {
	img := api.ImageData("img-bytes")
	withImages := equivHistory(6, 20, nil)
	withImages[1].Images = []api.ImageData{img}
	withImages[4].Images = []api.ImageData{img}

	cases := []struct {
		name      string
		projector bool
		numCtx    int
		truncate  bool
		msgs      []api.Message
		wantExact string // exact prompt, when short enough to pin whole
		wantSig   string // message ids present in the prompt, in order
		wantMedia int
	}{
		{
			name: "single message", numCtx: 4096, truncate: true,
			msgs:      equivHistory(1, 8, nil),
			wantExact: "m0:xxxxxxxx ",
			wantSig:   "m0:",
		},
		{
			name: "two messages fit", numCtx: 4096, truncate: true,
			msgs:      equivHistory(2, 8, nil),
			wantExact: "m0:xxxxxxxx m1:xxxxxxxx",
			wantSig:   "m0:,m1:",
		},
		{
			name: "system first plus 100 messages needing truncation", numCtx: 64, truncate: true,
			msgs:    append([]api.Message{{Role: "system", Content: "SYS"}}, equivHistory(100, 20, nil)...),
			wantSig: "SYS,m90:,m91:,m92:,m93:,m94:,m95:,m96:,m97:,m98:,m99:",
		},
		{
			name: "system messages interleaved in dropped region", numCtx: 40, truncate: true,
			msgs:    equivHistory(30, 20, map[int]bool{0: true, 5: true, 11: true}),
			wantSig: "m0:,m5:,m11:,m27:,m28:,m29:",
		},
		{
			name: "system message in kept region", numCtx: 40, truncate: true,
			msgs:    equivHistory(30, 20, map[int]bool{2: true, 27: true}),
			wantSig: "m2:,m25:,m26:,m27:,m28:,m29:",
		},
		{
			name: "images with projector", projector: true, numCtx: 1000, truncate: true,
			msgs: withImages, wantSig: "m2:,m3:,m4:,m5:", wantMedia: 1,
		},
		{
			name: "images without projector", numCtx: 2000, truncate: true,
			msgs: withImages, wantSig: "m0:,m1:,m2:,m3:,m4:,m5:", wantMedia: 2,
		},
		{
			name: "last message alone exceeds NumCtx", numCtx: 8, truncate: true,
			msgs: equivHistory(5, 200, nil), wantSig: "m4:",
		},
		{
			name: "truncate false keeps everything", numCtx: 8, truncate: false,
			msgs: equivHistory(5, 200, nil), wantSig: "m0:,m1:,m2:,m3:,m4:",
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			m := equivPromptModel(t, tt.projector)
			opts := &api.Options{Runner: api.Runner{NumCtx: tt.numCtx}}
			prompt, media, err := chatPrompt(t.Context(), m, equivTokenize(nil), opts, tt.msgs, nil, nil, tt.truncate)
			if err != nil {
				t.Fatal(err)
			}
			if tt.wantExact != "" && prompt != tt.wantExact {
				t.Errorf("prompt = %q, want %q", prompt, tt.wantExact)
			}
			t.Logf("sig=%s media=%d", equivPromptSig(prompt), len(media))
			if got := equivPromptSig(prompt); got != tt.wantSig {
				t.Errorf("prompt message ids = %q, want %q", got, tt.wantSig)
			}
			if tt.wantMedia >= 0 && len(media) != tt.wantMedia {
				t.Errorf("media = %d, want %d", len(media), tt.wantMedia)
			}
		})
	}
}

func TestChatPromptTruncationErrors(t *testing.T) {
	m := equivPromptModel(t, false)
	opts := &api.Options{Runner: api.Runner{NumCtx: 4}}
	wantErr := fmt.Errorf("boom")
	_, _, err := chatPrompt(t.Context(), m, func(context.Context, string) ([]int, error) { return nil, wantErr }, opts, equivHistory(3, 20, nil), nil, nil, true)
	if err != wantErr {
		t.Fatalf("err = %v, want %v", err, wantErr)
	}
	// With truncate=false the tokenizer must not be consulted.
	var calls atomic.Int64
	if _, _, err := chatPrompt(t.Context(), m, equivTokenize(&calls), opts, equivHistory(3, 20, nil), nil, nil, false); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 0 {
		t.Errorf("tokenize calls with truncate=false = %d, want 0", calls.Load())
	}
}

func TestChatPromptCallCount(t *testing.T) {
	for _, c := range []struct {
		name string
		msgs []api.Message
		max  int64
	}{
		{"1 message", equivHistory(1, 40, nil), 1},
		{"2 messages fit", equivHistory(2, 40, nil), 1},
		{"100 messages needing truncation", equivHistory(100, 2000, nil), int64(bits.Len(100)) + 1},
		{"200 messages needing truncation", equivHistory(200, 2000, nil), int64(bits.Len(200)) + 1},
	} {
		var calls atomic.Int64
		if _, _, err := chatPrompt(t.Context(), equivPromptModel(t, false), equivTokenize(&calls), &api.Options{Runner: api.Runner{NumCtx: 4096}}, c.msgs, nil, nil, true); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: tokenize calls=%d (each preceded by one renderPrompt; plus one final render)", c.name, calls.Load())
		if calls.Load() > c.max {
			t.Errorf("%s: tokenize calls = %d, want <= %d", c.name, calls.Load(), c.max)
		}
	}
}

// ---- native path ----

type equivNativeRunner struct {
	llm.LlamaServer
	applyCalls atomic.Int64
	tokCalls   atomic.Int64
	applyErr   error
	tokErr     error
}

func (r *equivNativeRunner) ApplyChatTemplate(_ context.Context, req llm.ChatRequest) (string, error) {
	r.applyCalls.Add(1)
	if r.applyErr != nil {
		return "", r.applyErr
	}
	var sb strings.Builder
	for _, m := range req.Messages {
		fmt.Fprintf(&sb, "<%s>%s", m.Role, m.Content)
	}
	return sb.String(), nil
}

func (r *equivNativeRunner) Tokenize(_ context.Context, s string) ([]int, error) {
	r.tokCalls.Add(1)
	if r.tokErr != nil {
		return nil, r.tokErr
	}
	return make([]int, len(s)/4), nil
}

func TestTruncateNativeChatMessagesEquivalence(t *testing.T) {
	img := api.ImageData("img-bytes")
	withImages := equivHistory(6, 20, nil)
	withImages[1].Images = []api.ImageData{img}
	withImages[4].Images = []api.ImageData{img}

	cases := []struct {
		name     string
		model    *Model
		opts     *api.Options
		truncate bool
		msgs     []api.Message
		want     string
	}{
		{name: "single message", opts: &api.Options{Runner: api.Runner{NumCtx: 4}}, truncate: true, msgs: equivHistory(1, 50, nil), want: "user/m0/img0"},
		{name: "two messages fit", opts: &api.Options{Runner: api.Runner{NumCtx: 4096}}, truncate: true, msgs: equivHistory(2, 8, nil), want: "user/m0/img0,assistant/m1/img0"},
		{name: "system first plus 100 messages", opts: &api.Options{Runner: api.Runner{NumCtx: 64}}, truncate: true, msgs: append([]api.Message{{Role: "system", Content: "SYS"}}, equivHistory(100, 20, nil)...), want: "system/SYS/img0,assistant/m93/img0,user/m94/img0,assistant/m95/img0,user/m96/img0,assistant/m97/img0,user/m98/img0,assistant/m99/img0"},
		{name: "system interleaved in dropped region", opts: &api.Options{Runner: api.Runner{NumCtx: 40}}, truncate: true, msgs: equivHistory(30, 20, map[int]bool{0: true, 5: true, 11: true}), want: "system/m0/img0,system/m5/img0,system/m11/img0,user/m28/img0,assistant/m29/img0"},
		{name: "system message in kept region", opts: &api.Options{Runner: api.Runner{NumCtx: 40}}, truncate: true, msgs: equivHistory(30, 20, map[int]bool{2: true, 27: true}), want: "system/m2/img0,user/m26/img0,system/m27/img0,user/m28/img0,assistant/m29/img0"},
		{name: "images with projector", model: &Model{ProjectorPaths: []string{"v"}}, opts: &api.Options{Runner: api.Runner{NumCtx: 300}}, truncate: true, msgs: withImages, want: "assistant/m5/img0"},
		{name: "images without projector", model: &Model{}, opts: &api.Options{Runner: api.Runner{NumCtx: 300}}, truncate: true, msgs: withImages, want: "user/m0/img0,assistant/m1/img1,user/m2/img0,assistant/m3/img0,user/m4/img1,assistant/m5/img0"},
		{name: "last message alone exceeds NumCtx", opts: &api.Options{Runner: api.Runner{NumCtx: 8}}, truncate: true, msgs: equivHistory(5, 200, nil), want: "user/m4/img0"},
		{name: "truncate false", opts: &api.Options{Runner: api.Runner{NumCtx: 8}}, truncate: false, msgs: equivHistory(5, 200, nil), want: "user/m0/img0,assistant/m1/img0,user/m2/img0,assistant/m3/img0,user/m4/img0"},
		{name: "nil opts", opts: nil, truncate: true, msgs: equivHistory(5, 200, nil), want: "user/m0/img0,assistant/m1/img0,user/m2/img0,assistant/m3/img0,user/m4/img0"},
		{name: "NumCtx zero", opts: &api.Options{}, truncate: true, msgs: equivHistory(5, 200, nil), want: "user/m0/img0,assistant/m1/img0,user/m2/img0,assistant/m3/img0,user/m4/img0"},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			r := &equivNativeRunner{}
			got, err := truncateNativeChatMessages(t.Context(), tt.model, r, tt.opts, llm.ChatRequest{Messages: tt.msgs}, tt.truncate)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("sig=%s", equivMsgSig(got))
			if diff := cmp.Diff(tt.want, equivMsgSig(got)); diff != "" {
				t.Errorf("messages (-want +got):\n%s", diff)
			}
		})
	}
}

func TestTruncateNativeChatMessagesErrors(t *testing.T) {
	msgs := equivHistory(4, 20, nil)
	for _, c := range []struct {
		name string
		r    *equivNativeRunner
	}{
		{"apply error", &equivNativeRunner{applyErr: fmt.Errorf("apply boom")}},
		{"tokenize error", &equivNativeRunner{tokErr: fmt.Errorf("tok boom")}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := truncateNativeChatMessages(t.Context(), nil, c.r, &api.Options{Runner: api.Runner{NumCtx: 4}}, llm.ChatRequest{Messages: msgs}, true)
			if err == nil || got != nil {
				t.Fatalf("got=%v err=%v, want nil + error", got, err)
			}
		})
	}
}

func TestTruncateNativeChatMessagesDoesNotMutateInput(t *testing.T) {
	msgs := append([]api.Message{{Role: "system", Content: "SYS"}}, equivHistory(50, 20, nil)...)
	before := equivMsgSig(msgs)
	if _, err := truncateNativeChatMessages(t.Context(), nil, &equivNativeRunner{}, &api.Options{Runner: api.Runner{NumCtx: 40}}, llm.ChatRequest{Messages: msgs}, true); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(before, equivMsgSig(msgs)); diff != "" {
		t.Errorf("input mutated (-before +after):\n%s", diff)
	}
}

func TestTruncateNativeCallCount(t *testing.T) {
	for _, n := range []int{1, 2, 100, 200} {
		r := &equivNativeRunner{}
		if _, err := truncateNativeChatMessages(t.Context(), nil, r, &api.Options{Runner: api.Runner{NumCtx: 4096}}, llm.ChatRequest{Messages: equivHistory(n, 2000, nil)}, true); err != nil {
			t.Fatal(err)
		}
		t.Logf("%d messages: ApplyChatTemplate calls=%d Tokenize calls=%d", n, r.applyCalls.Load(), r.tokCalls.Load())
		want := int64(bits.Len(uint(n))) + 1
		if n <= 1 {
			want = 0
		} else if n == 2 {
			want = 1
		}
		if r.applyCalls.Load() > want || r.tokCalls.Load() > want {
			t.Errorf("%d messages: apply=%d tokenize=%d, want <= %d", n, r.applyCalls.Load(), r.tokCalls.Load(), want)
		}
	}
}
