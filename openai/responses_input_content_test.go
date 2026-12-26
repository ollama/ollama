package openai

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/ollama/ollama/api"
)

func BenchmarkConvertResponsesContent(b *testing.B) {
	text := strings.Repeat("x", 256)
	for _, n := range []int{1, 32, 512} {
		b.Run(fmt.Sprintf("%d_parts", n), func(b *testing.B) {
			parts := make([]ResponsesContent, n)
			for i := range parts {
				parts[i] = ResponsesTextContent{Type: "input_text", Text: text}
			}
			b.ReportAllocs()
			b.SetBytes(int64(n * len(text)))
			for b.Loop() {
				got, _, err := convertResponsesContent(parts)
				if err != nil || len(got) != n*len(text) {
					b.Fatalf("got %d bytes, err = %v", len(got), err)
				}
			}
		})
	}
}

func TestResponsesReadableContent(t *testing.T) {
	const imageNotice = "\n\n[This image is unavailable. Attach the image again, or continue without the image.]\n\n"
	for _, tt := range []struct {
		name, item string
		want       api.Message
	}{
		{"reasoning", `{"type":"reasoning","summary":[{"type":"summary_text","text":"Read safely."}],"content":[{"type":"reasoning_text","text":"Keep <note> intact."},{"type":"text","text":"雪"}],"encrypted_content":"opaque-state"}`, api.Message{Role: "assistant", Thinking: "Read safely.\nKeep <note> intact.\n雪"}},
		{"reasoning without summary", `{"type":"reasoning","content":[{"type":"reasoning_text","text":"The note is intact."}]}`, api.Message{Role: "assistant", Thinking: "The note is intact."}},
		{"refusal", `{"role":"assistant","content":[{"type":"output_text","text":"Checking. "},{"type":"refusal","refusal":"I cannot delete the note."}]}`, api.Message{Role: "assistant", Content: "Checking. I cannot delete the note."}},
		{"unavailable image", `{"role":"user","content":[{"type":"input_text","text":"Before."},{"type":"input_image","file_id":"file_private"},{"type":"input_text","text":"After."}]}`, api.Message{Role: "user", Content: "Before." + imageNotice + "After."}},
		{"unavailable tool image", `{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"Before."},{"type":"input_image","file_id":"file_private"},{"type":"input_text","text":"After."}]}`, api.Message{Role: "tool", ToolCallID: "call_1", Content: "Before." + imageNotice + "After."}},
		{"unavailable agent image", `{"type":"agent_message","author":"worker","recipient":"root","content":[{"type":"input_image","file_id":"file_private"}]}`, api.Message{Role: "user", Content: "Agent message from \"worker\" to \"root\":\n" + imageNotice}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var req ResponsesRequest
			if err := json.Unmarshal([]byte(`{"model":"test","input":[`+tt.item+`]}`), &req); err != nil {
				t.Fatal(err)
			}
			chat, err := FromResponsesRequest(req)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff([]api.Message{tt.want}, chat.Messages); diff != "" {
				t.Fatalf("content changed (-want +got):\n%s", diff)
			}
			msg, _, err := compactionMessage(req.Input.Items[0])
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tt.want, msg); diff != "" {
				t.Fatalf("compaction changed content (-want +got):\n%s", diff)
			}
		})
	}
}

func TestResponsesRejectsUnrepresentableContent(t *testing.T) {
	for _, tt := range []struct{ name, item, want string }{
		{"missing image", `{"role":"user","content":[{"type":"input_image"}]}`, "image_url"},
		{"blank image reference", `{"role":"user","content":[{"type":"input_image","file_id":"  "}]}`, "image_url"},
		{"malformed image with reference", `{"role":"user","content":[{"type":"input_image","file_id":"file_private","image_url":"data:image/png;base64,%%%"}]}`, "invalid image input"},
		{"unknown reasoning", `{"type":"reasoning","content":[{"type":"future_reasoning","text":"private-content"}]}`, "unsupported reasoning content type"},
		{"missing reasoning text", `{"type":"reasoning","content":[{"type":"reasoning_text"}]}`, "requires text"},
		{"null reasoning text", `{"type":"reasoning","content":[{"type":"text","text":null}]}`, "requires text"},
		{"missing refusal", `{"role":"assistant","content":[{"type":"refusal"}]}`, "requires refusal"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(`{"model":"test","input":[{"role":"user","content":"Before."},` + tt.item + `,{"role":"user","content":"After."}]}`)
			var req ResponsesRequest
			err := json.Unmarshal(body, &req)
			if err == nil {
				_, err = FromResponsesRequest(req)
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) || strings.Contains(err.Error(), "private-content") || strings.Contains(err.Error(), "file_private") {
				t.Fatalf("error = %v, want safe error containing %q", err, tt.want)
			}
			if _, err := PrepareStandaloneCompaction(body); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("compaction error = %v, want %q", err, tt.want)
			}
		})
	}
}
