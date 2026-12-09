package renderers

import (
	"errors"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type Molmo3Renderer struct {
	useImgTags bool
}

func (r *Molmo3Renderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if len(tools) > 0 {
		return "", errors.New("molmo3: tools are not supported")
	}

	messages = slices.DeleteFunc(slices.Clone(messages), func(message api.Message) bool {
		return message.Role == "system"
	})

	// Treat adjacent user fragments as one turn before validating roles.
	merged := make([]api.Message, 0, len(messages))
	for i := 0; i < len(messages); {
		message := messages[i]
		i++
		if message.Role == "user" && len(message.ToolCalls) == 0 {
			var content strings.Builder
			content.WriteString(message.Content)
			message.Images = slices.Clone(message.Images)
			for i < len(messages) && messages[i].Role == "user" && len(messages[i].ToolCalls) == 0 {
				content.WriteString(messages[i].Content)
				message.Images = append(message.Images, messages[i].Images...)
				i++
			}
			message.Content = content.String()
		}
		merged = append(merged, message)
	}
	messages = merged

	totalImages := 0
	for _, message := range messages {
		totalImages += len(message.Images)
	}

	var out strings.Builder
	imageIndex := 0
	for i, message := range messages {
		if len(message.ToolCalls) > 0 {
			return "", errors.New("molmo3: tools are not supported")
		}
		if strings.Contains(message.Content, "<|video|>") {
			return "", errors.New("molmo3: video is not supported")
		}

		var content strings.Builder
		for range message.Images {
			imageIndex++
			if totalImages > 1 {
				content.WriteString("Image ")
				content.WriteString(strconv.Itoa(imageIndex))
			}
			if r.useImgTags {
				content.WriteString("[img-")
				content.WriteString(strconv.Itoa(imageIndex - 1))
				content.WriteString("]")
			} else {
				content.WriteString("<|image|>")
			}
		}
		content.WriteString(message.Content)

		switch {
		case message.Role == "user" && i%2 == 0:
			if i > 0 {
				out.WriteString("<|im_end|>\n")
			}
			out.WriteString("<|im_start|>user\n")
			out.WriteString(content.String())
			out.WriteString("<|im_end|>\n")
		case message.Role == "assistant" && i%2 == 1:
			out.WriteString("<|im_start|>assistant\n")
			out.WriteString(content.String())
		default:
			return "", errors.New("molmo3: conversation roles must alternate user/assistant/user/assistant/...")
		}
	}
	if len(messages) == 0 || messages[len(messages)-1].Role != "assistant" {
		out.WriteString("<|im_start|>assistant\n")
	}
	return out.String(), nil
}

func (r *Molmo3Renderer) LeadingBOS() string { return "" }

func (r *Molmo3Renderer) Thinking() *model.Thinking { return nil }
