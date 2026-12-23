package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
)

func glimmerHTTP(t *testing.T, s *Server, body []byte) *httptest.ResponseRecorder {
	t.Helper()
	r := gin.New()
	r.POST("/v1/chat/completions", middleware.ChatMiddlewareWithModel(lookupChatModel), s.ChatHandler)
	w := NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	r.ServeHTTP(w, req)
	return w.ResponseRecorder
}

func TestGlimmerChatContract(t *testing.T) {
	const request = `{"model":"sample-glimmer","messages":[{"role":"user","content":"hello"}]`
	const tools = `,"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{}}}}}]`
	const thought = ` to=self<|message|>Two<|eom|><|start|>assistant to=user<|message|>Three`
	const answer = ` to=user<|message|>One<|eom|><|start|>assistant` + thought
	const partial = ` to=lookup<|message|><atem:invoke name="lookup"><atem:parameter name="q">value`
	s, mock := newGlimmerChatServer(t, "sample-glimmer", "glimmer-1.5")
	for _, tt := range []struct {
		name, params, raw, match string
		status                   int
		want, absent             []string
		skip                     bool
	}{
		{"ordered", `,"stream":true`, answer, "", 200, []string{`"role":"assistant"`, `"content":"One"`, `"reasoning_content":"Two"`, `"content":"\n\nThree"`, `"finish_reason":"stop"`, `data: [DONE]`}, nil, false},
		{"hide", `,"include_reasoning":false`, thought, "", 200, []string{`"content":"Three"`}, []string{"Two"}, false},
		{"conflict", `,"include_reasoning":true,"reasoning":{"exclude":true}`, "", "", 400, []string{"Conflicting reasoning visibility controls"}, nil, true},
		{"matched", tools + `,"stop":"STOP"`, partial, "STOP", 200, []string{`"content":null`, `"finish_reason":"stop"`}, []string{"atem:", "tool_calls"}, false},
		{"native eos", tools + `,"stop":"STOP"`, partial, "<|eot|>", 502, []string{"invalid_tool_output"}, nil, false},
		{"invalid stream", tools + `,"stream":true`, partial, "", 200, []string{`"role":"assistant"`, `"error"`, `data: [DONE]`}, []string{"finish_reason", "atem:"}, false},
		{"no tool", tools + `,"tool_choice":"none"`, partial, "", 200, []string{"atem:invoke"}, []string{"tool_calls"}, false},
		{"invalid declaration", strings.Replace(tools, `"q":{}`, `"q":{"$ref":"bad"}`, 1), "", "", 400, []string{"invalid_tool_schema"}, nil, true},
		{"precision", tools, partial[:strings.LastIndex(partial, "value")] + `{"z":9007199254740993,"a":10.0}</atem:parameter></atem:invoke>`, "", 200, []string{`\"z\": 9007199254740993, \"a\": 10.0`, `"finish_reason":"tool_calls"`}, nil, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			called := false
			mock.CompletionFn = func(_ context.Context, r llm.CompletionRequest, yield func(llm.CompletionResponse)) error {
				called = true
				reason := llm.DoneReasonStop
				if tt.name == "precision" {
					reason = llm.DoneReasonLength
				}
				yield(llm.CompletionResponse{Content: tt.raw, Done: true, DoneReason: reason, MatchedStop: &tt.match})
				return nil
			}
			w := glimmerHTTP(t, s, []byte(request+tt.params+"}"))
			body := w.Body.String()
			if w.Code != tt.status || tt.skip == called {
				t.Fatalf("status=%d called=%t, got %s", w.Code, called, body)
			}
			if !strings.HasPrefix(body, "data:") && !json.Valid(w.Body.Bytes()) {
				t.Fatal(body)
			}
			remain := body
			for _, want := range tt.want {
				_, after, ok := strings.Cut(remain, want)
				if !ok {
					t.Fatalf("missing/out of order %q: %s", want, body)
				}
				if strings.HasPrefix(body, "data:") {
					remain = after
				}
			}
			for _, bad := range tt.absent {
				if strings.Contains(body, bad) {
					t.Fatalf("unexpected %q: %s", bad, body)
				}
			}
		})
	}
}

func TestGlimmerHistoryAndTemplateControls(t *testing.T) {
	const body = `{"model":"sample-history","chat_template_kwargs":{"current_date":"2025-08-17","knowledge_cutoff":"2001-12-05","cutoff_date":"2002-01-04"},"messages":[{"role":"user","content":"old"},{"role":"assistant","content":null,"reasoning_content":"thinking","tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":"{\"id\":9007199254740993}"}},{"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":"b","content":"result-b"},{"role":"tool","tool_call_id":"a","content":"result-a"}]}`
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		t.Run(profile, func(t *testing.T) {
			s, mock := newGlimmerChatServer(t, "sample-history", profile)
			mock.CompletionResponse = llm.CompletionResponse{Content: "yes", Done: true}
			w := glimmerHTTP(t, s, []byte(body))
			if w.Code != 200 {
				t.Fatalf("%d %s", w.Code, w.Body.String())
			}
			prompt := mock.CompletionRequest.Prompt
			date := "2001-12-05"
			if profile == "glimmer-1.5" {
				date = "2002-01-04"
			}
			for _, part := range []string{date, "2025-08-17", "lookup.lookup", "9007199254740993", "result-a", "result-b"} {
				_, after, ok := strings.Cut(prompt, part)
				if !ok {
					t.Fatalf("missing %q in prompt %s", part, prompt)
				}
				prompt = after
			}
			if !strings.HasSuffix(prompt, "<\x7cstart\x7c>assistant") {
				t.Fatal(prompt)
			}
		})
	}
}

func TestGlimmerDeferredDeclarationStillValidates(t *testing.T) {
	s, mock := newGlimmerChatServer(t, "sample-deferred", "glimmer-1.5")
	const req = `{"model":"sample-deferred","messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"deferred_render_mode":"tool_name_only"},"tools":[{"type":"function","function":{"name":"lookup","description":"not sent to the model","defer_loading":true,"parameters":{"type":"object","required":["q"],"properties":{"q":{"type":"integer"}}}}}]}`
	for _, tc := range []struct {
		value  string
		status int
		want   string
	}{{"42", 200, `\"q\": 42`}, {"wrong", 502, "invalid_tool_output"}} {
		mock.CompletionResponse = llm.CompletionResponse{Content: " to=lookup<\x7cmessage\x7c>" + `<atem:invoke name="lookup"><atem:parameter name="q">` + tc.value + `</atem:parameter></atem:invoke>`, Done: true}
		w := glimmerHTTP(t, s, []byte(req))
		if w.Code != tc.status || !strings.Contains(w.Body.String(), tc.want) {
			t.Errorf("got %d %s", w.Code, w.Body.String())
		}
		p := mock.CompletionRequest.Prompt
		if !strings.Contains(p, `"description": "[deferred: use tool_search to load full schema]", "defer_loading": true}`) || strings.Contains(p, `not sent to the model`) || strings.Contains(p, `"required": ["q"]`) {
			t.Error("deferred schema leaked into prompt")
		}
	}
}

func TestGlimmerHTTPImageParts(t *testing.T) {
	const image = `{"type":"image_url","image_url":{"url":"data:image/png;base64,AQ=="}}`
	const image2 = `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,Ag=="}}`
	const request = `{"model":"sample-image","messages":[{"role":"user","content":[`
	const end = `]}]}`
	for _, profile := range []string{"glimmer", "glimmer-1.5"} {
		t.Run(profile, func(t *testing.T) {
			s, mock := newGlimmerChatServer(t, "sample-image", profile)
			mock.CompletionResponse = llm.CompletionResponse{Content: "ok", Done: true}
			w := glimmerHTTP(t, s, []byte(request+`{"type":"text","text":"left [img] [img-00] [img-0] 東京"},`+image+`,{"type":"text","text":"middle"},`+image2+`,{"type":"text","text":"right"}`+end))
			if w.Code != 200 {
				t.Fatalf("status %d: %s", w.Code, w.Body.String())
			}
			got := mock.CompletionRequest
			if !strings.Contains(got.Prompt, "left [img] [img-00] [img-0] 東京[img-0]middle[img-1]right") || strings.Count(got.Prompt, "<\x7cstart\x7c>user") != 1 {
				t.Errorf("multipart message was split: %s", got.Prompt)
			}
			if len(got.Media) != 2 || !bytes.Equal(got.Media[0].Data, []byte{1}) || !bytes.Equal(got.Media[1].Data, []byte{2}) {
				t.Errorf("wrong attachments: %v", got.Media)
			}
			for i, m := range got.Media {
				label := "[img-" + strconv.Itoa(i) + "]"
				if len(m.TagOffsets) != 1 || m.TagOffsets[0] != strings.LastIndex(got.Prompt, label) {
					t.Errorf("image %d positions %v", i, m.TagOffsets)
				}
			}
			for _, tc := range []struct{ parts, code string }{
				{strings.Repeat(image+",", 8) + image, "invalid_image"},
				{`{"type":"image_url","image_url":{"url":"data:image/png;base64,@@@@"}}`, "invalid_image"},
				{`{"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}`, "invalid_image"},
				{`{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AQ=="}}`, "invalid_value"},
			} {
				mock.CompletionFn = func(context.Context, llm.CompletionRequest, func(llm.CompletionResponse)) error {
					t.Error("invalid image reached generation")
					return nil
				}
				w = glimmerHTTP(t, s, []byte(request+tc.parts+end))
				if w.Code != 400 || !strings.Contains(w.Body.String(), `"code":"`+tc.code+`"`) {
					t.Errorf("got %d: %s", w.Code, w.Body.String())
				}
			}
		})
	}
}

func TestGlimmerStopsCancelOnce(t *testing.T) {
	s, mock := newGlimmerChatServer(t, "sample-stop", "glimmer-1.5")
	for _, stream := range []bool{false, true} {
		cancelled := make(chan bool, 1)
		mock.CompletionFn = func(ctx context.Context, r llm.CompletionRequest, send func(llm.CompletionResponse)) error {
			if len(r.Options.Stop) != 0 {
				t.Errorf("passed content-only stop to raw runner: %v", r.Options.Stop)
			}
			for _, text := range []string{" to=self<\x7cmessage\x7c>privateEND", "<\x7ceom\x7c><\x7cstart\x7c>assistant to=user<\x7cmessage\x7c>okE", "NDafter"} {
				if ctx.Err() != nil {
					t.Error("premature cancellation")
					break
				}
				send(llm.CompletionResponse{Content: text})
			}
			cancelled <- ctx.Err() != nil
			// A queued callback cannot revive the stopped turn or add another finish.
			send(llm.CompletionResponse{Content: "extra", Done: true})
			return ctx.Err()
		}
		b := []byte(`{"model":"sample-stop","messages":[{"role":"user","content":"hi"}],"stop":"END","stream":` + strconv.FormatBool(stream) + `}`)
		w := glimmerHTTP(t, s, b)
		body := w.Body.String()
		if !<-cancelled || w.Code != 200 || !strings.Contains(body, "privateEND") || !strings.Contains(body, `"content":"ok"`) || strings.Contains(body, "after") || strings.Contains(body, "extra") || strings.Count(body, `"finish_reason"`) != 1 || stream && strings.Count(body, "[DONE]") != 1 {
			t.Fatalf("stream %t got %d %s", stream, w.Code, body)
		}
	}
}

func TestGlimmerDeepToolArgument(t *testing.T) {
	// The pinned Python runtime accepts this depth. Muse's function.arguments
	// is a JSON string; do not wrap the inner value in a second JSON container.
	value := strings.Repeat("[", 10000) + "0" + strings.Repeat("]", 10000)
	s, mock := newGlimmerChatServer(t, "sample-depth", "glimmer")
	mock.CompletionResponse = llm.CompletionResponse{Content: " to=lookup<\x7cmessage\x7c>" + `<atem:invoke name="lookup"><atem:parameter name="q">` + value + `</atem:parameter></atem:invoke>`, Done: true}
	for _, stream := range []bool{false, true} {
		body := []byte(`{"model":"sample-depth","messages":[{"role":"user","content":"ok"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"properties":{"q":{"type":"array"}}}}}],"stream":` + strconv.FormatBool(stream) + `}`)
		w := glimmerHTTP(t, s, body)
		response := w.Body.String()
		if w.Code != 200 || !strings.Contains(response, value) || strings.Count(response, `"finish_reason":"tool_calls"`) != 1 {
			t.Fatalf("stream %t status=%d len=%d", stream, w.Code, len(response))
		}
	}
}

func TestGlimmerGenerateRawAndParsed(t *testing.T) {
	s, mock := newGlimmerChatServer(t, "sample-generate", "glimmer")
	const completion = " to=self<\x7cmessage\x7c>draft<\x7ceom\x7c><\x7cstart\x7c>assistant to=user<\x7cmessage\x7c>final"
	mock.CompletionResponse = llm.CompletionResponse{Content: completion, Done: true}
	for _, raw := range []bool{false, true} {
		req := api.GenerateRequest{Model: "sample-generate", Prompt: "hello", Raw: raw, Stream: new(false)}
		if !raw {
			req.System = "Reasoning effort: low."
		}
		w := createRequest(t, s.GenerateHandler, req)
		var got api.GenerateResponse
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &got) != nil || !got.Done {
			t.Fatalf("status %d: %s", w.Code, w.Body.String())
		}
		if raw {
			if got.Response != completion || got.Thinking != "" || mock.CompletionRequest.Prompt != "hello" {
				t.Errorf("raw completion changed: %s", w.Body.String())
			}
			continue
		}
		if got.Response != "final" || got.Thinking != "draft" || !strings.Contains(mock.CompletionRequest.Prompt, "Reasoning strength: low.") {
			t.Errorf("response %s; prompt: %s", w.Body.String(), mock.CompletionRequest.Prompt)
		}
	}
}
