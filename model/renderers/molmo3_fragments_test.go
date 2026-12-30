package renderers

import (
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestMolmo3RendererUserFragments(t *testing.T) {
	toolCall := api.ToolCall{Function: api.ToolCallFunction{Name: "noop"}}
	for _, tc := range []struct {
		name     string
		messages []api.Message
		want     string
		wantErr  string
	}{
		{
			name: "text image text",
			messages: []api.Message{
				{Role: "user", Content: "Describe "},
				{Role: "user", Images: []api.ImageData{api.ImageData("image-a")}},
				{Role: "user", Content: "this image."},
			},
			want: "<|im_start|>user\n[img-0]Describe this image.<|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name: "images across fragments and turns",
			messages: []api.Message{
				{Role: "user", Content: "Compare ", Images: []api.ImageData{api.ImageData("image-a")}},
				{Role: "user", Content: "these.", Images: []api.ImageData{api.ImageData("image-b")}},
				{Role: "assistant", Content: "Different."},
				{Role: "user", Content: "And "},
				{Role: "system", Content: "<|video|>", Images: []api.ImageData{api.ImageData("ignored")}, ToolCalls: []api.ToolCall{toolCall}},
				{Role: "user", Content: "this?", Images: []api.ImageData{api.ImageData("image-c")}},
				{Role: "assistant", Content: "This is"},
			},
			want: "<|im_start|>user\nImage 1[img-0]Image 2[img-1]Compare these.<|im_end|>\n<|im_start|>assistant\nDifferent.<|im_end|>\n<|im_start|>user\nImage 3[img-2]And this?<|im_end|>\n<|im_start|>assistant\nThis is",
		},
		{
			name: "empty fragments preserve whitespace",
			messages: []api.Message{
				{Role: "user"},
				{Role: "user", Content: " a\n"},
				{Role: "user"},
				{Role: "user", Content: "b "},
			},
			want: "<|im_start|>user\n a\nb <|im_end|>\n<|im_start|>assistant\n",
		},
		{
			name: "tool calls in later fragment",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "user", ToolCalls: []api.ToolCall{toolCall}},
			},
			wantErr: "tools are not supported",
		},
		{
			name: "tool calls in first fragment",
			messages: []api.Message{
				{Role: "user", ToolCalls: []api.ToolCall{toolCall}},
				{Role: "user", Content: "Hi"},
			},
			wantErr: "tools are not supported",
		},
		{
			name: "video in later fragment",
			messages: []api.Message{
				{Role: "user", Content: "Describe "},
				{Role: "user", Content: "<|video|>"},
			},
			wantErr: "video is not supported",
		},
		{
			name: "consecutive assistants remain invalid",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "user", Content: "!"},
				{Role: "assistant", Content: "Hello"},
				{Role: "assistant", Content: "again"},
			},
			wantErr: "roles must alternate user/assistant",
		},
	} {
		for _, renderer := range []Molmo3Renderer{{}, {useImgTags: true}} {
			t.Run(tc.name+"/tags="+strconv.FormatBool(renderer.useImgTags), func(t *testing.T) {
				got, err := renderer.Render(tc.messages, nil, nil)
				if tc.wantErr != "" {
					if err == nil || !strings.Contains(err.Error(), tc.wantErr) || got != "" {
						t.Fatalf("Render = %q, %v; want empty prompt and %q", got, err, tc.wantErr)
					}
					return
				}
				want := tc.want
				if !renderer.useImgTags {
					want = strings.NewReplacer("[img-0]", "<|image|>", "[img-1]", "<|image|>", "[img-2]", "<|image|>").Replace(want)
				}
				if err != nil || got != want {
					t.Fatalf("Render = %q, %v; want %q", got, err, want)
				}
			})
		}
	}
}

func TestMolmo3RendererUserFragmentsDoNotMutateInputs(t *testing.T) {
	images := []api.ImageData{api.ImageData("first"), api.ImageData("sentinel")}
	messages := []api.Message{
		{Role: "system", Content: "ignored"},
		{Role: "user", Content: "Describe ", Images: images[:1]},
		{Role: "user", Content: "these.", Images: []api.ImageData{api.ImageData("second")}},
	}
	originalMessages := slices.Clone(messages)
	originalImages := slices.Clone(images)
	for range 2 {
		if _, err := (&Molmo3Renderer{}).Render(messages, nil, nil); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(messages, originalMessages) || !reflect.DeepEqual(images, originalImages) {
			t.Fatal("Render mutated the input messages or image backing array")
		}
	}
}
