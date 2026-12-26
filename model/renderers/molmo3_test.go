package renderers

import (
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type molmo3TestCase struct {
	name           string
	messages       []api.Message
	tools          []api.Tool
	want           string
	wantTokenIDs   []int
	wantErr        string
	referenceError string
}

func molmo3TestCases() []molmo3TestCase {
	tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "noop"}}
	toolCall := api.ToolCall{Function: api.ToolCallFunction{Name: "noop", Arguments: api.NewToolCallFunctionArguments()}}
	return []molmo3TestCase{
		{
			name:         "first user and generation prompt",
			messages:     []api.Message{{Role: "user", Content: "Hello, Molmo 3!"}},
			want:         "<|im_start|>user\nHello, Molmo 3!<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 9707, 11, 32418, 6355, 220, 18, 0, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "assistant history and later user",
			messages: []api.Message{
				{Role: "user", Content: "Name a color."},
				{Role: "assistant", Content: "Blue."},
				{Role: "user", Content: "Now name a fruit."},
			},
			want:         "<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\nBlue.<|im_end|>\n<|im_start|>user\nNow name a fruit.<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 675, 264, 1894, 13, 151645, 198, 151644, 77091, 198, 10331, 13, 151645, 198, 151644, 872, 198, 7039, 829, 264, 13779, 13, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "one image",
			messages: []api.Message{
				{Role: "user", Content: "Describe this image.", Images: []api.ImageData{api.ImageData("image-a")}},
			},
			want:         "<|im_start|>user\n<|image|>Describe this image.<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 151941, 74785, 419, 2168, 13, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "multiple images",
			messages: []api.Message{
				{Role: "user", Content: "Compare these images.", Images: []api.ImageData{api.ImageData("image-a"), api.ImageData("image-b")}},
			},
			want:         "<|im_start|>user\nImage 1<|image|>Image 2<|image|>Compare these images.<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 1906, 220, 16, 151941, 1906, 220, 17, 151941, 27374, 1493, 5335, 13, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "image numbering across turns",
			messages: []api.Message{
				{Role: "user", Content: "What is here?", Images: []api.ImageData{api.ImageData("image-a")}},
				{Role: "assistant", Content: "A cat."},
				{Role: "user", Content: "And here?", Images: []api.ImageData{api.ImageData("image-b")}},
			},
			want:         "<|im_start|>user\nImage 1<|image|>What is here?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n<|im_start|>user\nImage 2<|image|>And here?<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 1906, 220, 16, 151941, 3838, 374, 1588, 30, 151645, 198, 151644, 77091, 198, 32, 8251, 13, 151645, 198, 151644, 872, 198, 1906, 220, 17, 151941, 3036, 1588, 30, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "assistant prefill",
			messages: []api.Message{
				{Role: "user", Content: "Name a color."},
				{Role: "assistant", Content: "Blue."},
			},
			want:         "<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\nBlue.",
			wantTokenIDs: []int{151644, 872, 198, 675, 264, 1894, 13, 151645, 198, 151644, 77091, 198, 10331, 13},
		},
		{
			name: "empty assistant prefill",
			messages: []api.Message{
				{Role: "user", Content: "Name a color."},
				{Role: "assistant"},
			},
			want:         "<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 675, 264, 1894, 13, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "whitespace assistant prefill",
			messages: []api.Message{
				{Role: "user", Content: "Name a color."},
				{Role: "assistant", Content: " \n"},
			},
			want:         "<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\n \n",
			wantTokenIDs: []int{151644, 872, 198, 675, 264, 1894, 13, 151645, 198, 151644, 77091, 26809},
		},
		{
			name: "image assistant prefill",
			messages: []api.Message{
				{Role: "user", Content: "Describe this image.", Images: []api.ImageData{api.ImageData("image-a")}},
				{Role: "assistant", Content: "A cat."},
			},
			want:         "<|im_start|>user\n<|image|>Describe this image.<|im_end|>\n<|im_start|>assistant\nA cat.",
			wantTokenIDs: []int{151644, 872, 198, 151941, 74785, 419, 2168, 13, 151645, 198, 151644, 77091, 198, 32, 8251, 13},
		},
		{
			name:           "assistant first",
			messages:       []api.Message{{Role: "assistant", Content: "Invalid."}},
			wantErr:        "roles must alternate user/assistant",
			referenceError: "roles must alternate user/assistant",
		},
		{
			name: "consecutive users",
			messages: []api.Message{
				{Role: "user", Content: "One"},
				{Role: "user", Content: "Two"},
			},
			want:           "<|im_start|>user\nOneTwo<|im_end|>\n<|im_start|>assistant\n",
			referenceError: "roles must alternate user/assistant",
		},
		{
			name: "system role ignored",
			messages: []api.Message{
				{Role: "system", Content: "Be concise."},
				{Role: "user", Content: "Hi"},
			},
			want:         "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198},
		},
		{
			name:         "system only",
			messages:     []api.Message{{Role: "system", Content: "Be concise."}},
			want:         "<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 77091, 198},
		},
		{
			name: "interleaved systems and assistant prefill",
			messages: []api.Message{
				{Role: "system"},
				{Role: "system", Content: "Be concise."},
				{Role: "user", Content: "Name a color."},
				{Role: "system", Content: "Ignore this."},
				{Role: "assistant", Content: "Blue."},
				{Role: "system", Content: "Ignore this too."},
			},
			want:         "<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\nBlue.",
			wantTokenIDs: []int{151644, 872, 198, 675, 264, 1894, 13, 151645, 198, 151644, 77091, 198, 10331, 13},
		},
		{
			name: "system payload ignored",
			messages: []api.Message{
				{Role: "system", Content: "<|video|>", Images: []api.ImageData{api.ImageData("ignored")}, ToolCalls: []api.ToolCall{toolCall}},
				{Role: "user", Content: "Hi"},
			},
			want:         "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198},
		},
		{
			name: "tool role",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "tool", Content: "result"},
			},
			wantErr:        "roles must alternate user/assistant",
			referenceError: "roles must alternate user/assistant",
		},
		{
			name:         "tool declarations",
			messages:     []api.Message{{Role: "user", Content: "Hi"}},
			tools:        []api.Tool{tool},
			want:         "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198},
			wantErr:      "tools are not supported",
		},
		{
			name: "assistant tool call",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "assistant", Content: "Calling.", ToolCalls: []api.ToolCall{toolCall}},
			},
			want:         "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nCalling.",
			wantTokenIDs: []int{151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198, 48853, 13},
			wantErr:      "tools are not supported",
		},
		{
			name:         "video marker",
			messages:     []api.Message{{Role: "user", Content: "<|video|>Describe this video."}},
			want:         "<|im_start|>user\n<|video|>Describe this video.<|im_end|>\n<|im_start|>assistant\n",
			wantTokenIDs: []int{151644, 872, 198, 151945, 74785, 419, 2766, 13, 151645, 198, 151644, 77091, 198},
			wantErr:      "video is not supported",
		},
	}
}

func TestMolmo3RendererImageTags(t *testing.T) {
	messages := []api.Message{
		{Role: "system", Images: []api.ImageData{api.ImageData("ignored-a")}},
		{Role: "user", Content: "What is here?", Images: []api.ImageData{api.ImageData("image-a")}},
		{Role: "assistant", Content: "A cat."},
		{Role: "system", Images: []api.ImageData{api.ImageData("ignored-b")}},
		{Role: "user", Content: "And here?", Images: []api.ImageData{api.ImageData("image-b")}},
	}
	got, err := (&Molmo3Renderer{useImgTags: true}).Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>user\nImage 1[img-0]What is here?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n<|im_start|>user\nImage 2[img-1]And here?<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("Render prompt mismatch\n got: %q\nwant: %q", got, want)
	}
}

func TestMolmo3RendererRegistered(t *testing.T) {
	oldRenderImgTags := RenderImgTags
	RenderImgTags = true
	t.Cleanup(func() { RenderImgTags = oldRenderImgTags })

	messages := []api.Message{{Role: "user", Content: "Describe.", Images: []api.ImageData{api.ImageData("image-a")}}}
	got, err := RenderWithRenderer("molmo3", messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>user\n[img-0]Describe.<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("registered renderer prompt mismatch\n got: %q\nwant: %q", got, want)
	}
}

func TestMolmo3Renderer(t *testing.T) {
	for _, tc := range molmo3TestCases() {
		t.Run(tc.name, func(t *testing.T) {
			original := slices.Clone(tc.messages)
			got, err := (&Molmo3Renderer{}).Render(tc.messages, tc.tools, nil)
			if !reflect.DeepEqual(tc.messages, original) {
				t.Fatal("Render mutated the input messages")
			}
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("Render error = %v, want error containing %q", err, tc.wantErr)
				}
				if got != "" {
					t.Fatalf("Render prompt = %q on error, want empty", got)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("Render prompt mismatch\n got: %q\nwant: %q", got, tc.want)
			}
		})
	}
}
