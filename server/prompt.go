package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
)

// tokenizeFunc tokenizes a prompt and its segments, if any.
type tokenizeFunc func(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error)

// promptTokenizer counts a prompt's tokens as r will tokenize it.
func promptTokenizer(r llm.LlamaServer) tokenizeFunc {
	return func(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error) {
		if st, ok := r.(llm.SegmentTokenizer); ok && segments != nil {
			return st.TokenizeSegments(ctx, prompt, segments)
		}
		return r.Tokenize(ctx, prompt)
	}
}

// chatMessagesFrom retains all instructions and the suffix at start.
// Give each render its own slice because templates can merge adjacent turns.
func chatMessagesFrom(msgs []api.Message, start int) []api.Message {
	var system []api.Message
	for _, msg := range msgs[:start] {
		if msg.Role == "system" || msg.Role == "developer" {
			system = append(system, msg)
		}
	}
	return append(system, msgs[start:]...)
}

// /api/generate still preflights model examples before assembling a raw
// completion. Keep its legacy image estimate out of the chat request path.
func truncateGenerateMessages(m *Model, msgs []api.Message, limit int, count func([]api.Message) (int, error)) ([]api.Message, error) {
	for i := range msgs {
		candidate := chatMessagesFrom(msgs, i)
		n, err := count(candidate)
		if err != nil {
			return nil, err
		}
		if m.ProjectorPaths != nil {
			n += 768 * countChatImages(candidate)
		}
		if n <= limit || i == len(msgs)-1 {
			// Rendering can merge adjacent messages in the candidate.
			return chatMessagesFrom(msgs, i), nil
		}
	}
	return msgs, nil
}

func generateChatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (string, []llm.MediaData, []llm.PromptSegment, error) {
	if truncate {
		var err error
		msgs, err = truncateGenerateMessages(m, msgs, opts.NumCtx, func(candidate []api.Message) (int, error) {
			p, segs, err := renderPromptWithSegments(m, candidate, tools, think)
			if err != nil {
				return 0, err
			}
			tokens, err := tokenize(ctx, p, segs)
			return len(tokens), err
		})
		if err != nil {
			return "", nil, nil, err
		}
	}
	return renderChatPrompt(m, msgs, tools, think)
}

func renderChatPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, []llm.MediaData, []llm.PromptSegment, error) {
	renderMsgs, media, err := imageTaggedMessages(m, msgs, false)
	if err != nil {
		return "", nil, nil, err
	}

	if len(media) > 0 && m.IsMLX() && (m.Config.Renderer == "inkling2" || m.Config.Renderer == "glimmer-1.5") {
		render := renderers.RenderInkling2WithImages
		if m.Config.Renderer == "glimmer-1.5" {
			render = renderers.RenderGlimmer15WithImages
		}
		prompt, offsets, err := render(renderMsgs, tools, think)
		if err != nil {
			return "", nil, nil, err
		}
		for i := range media {
			media[i].TagOffsets = offsets[media[i].ID]
		}
		return prompt, media, nil, nil
	}

	prompt, segments, err := renderPromptWithSegments(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, err
	}
	return prompt, media, segments, nil
}

// renderPromptWithSegments keeps the text and tokenization boundaries from
// the same render, both when measuring the prompt and after tagging images.
func renderPromptWithSegments(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, []llm.PromptSegment, error) {
	if m.Config.Renderer != "" {
		rendered, err := renderers.RenderSegmentsWithRenderer(resolveRendererName(m), msgs, tools, think)
		if err != nil {
			return "", nil, err
		}
		if rendered != nil {
			segments := make([]llm.PromptSegment, len(rendered))
			for i, s := range rendered {
				segments[i] = llm.PromptSegment{Text: s.Text, Content: s.Content}
			}
			return joinPromptSegments(segments), segments, nil
		}
	}
	prompt, err := renderPrompt(m, msgs, tools, think)
	return prompt, nil, err
}

func imageTaggedMessages(m *Model, msgs []api.Message, clearImages bool) ([]api.Message, []llm.MediaData, error) {
	renderMsgs := slices.Clone(msgs)
	var media []llm.MediaData

	for cnt, msg := range renderMsgs {
		if m.Config.Renderer == "molmo3" && msg.Role == "system" {
			continue
		}
		if slices.Contains(m.Config.ModelFamilies, "mllama") && len(msg.Images) > 1 {
			return nil, nil, errors.New("this model only supports one image while more than one image requested")
		}

		var prefix string
		prompt := msg.Content

		for _, i := range msg.Images {
			mediaData := llm.NewMediaData(len(media), i)
			media = append(media, mediaData)

			if m.Config.Renderer != "" {
				continue
			}

			// The prompt marker is still image-named for compatibility with
			// existing templates and llama-server media marker replacement.
			imgTag := fmt.Sprintf("[img-%d]", mediaData.ID)
			if !strings.Contains(prompt, "[img]") {
				prefix += imgTag
			} else {
				prompt = strings.Replace(prompt, "[img]", imgTag, 1)
			}
		}

		if m.Config.Renderer == "" {
			renderMsgs[cnt].Content = prefix + prompt
		}
		if clearImages {
			renderMsgs[cnt].Images = nil
		}
	}

	return renderMsgs, media, nil
}

func renderPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if m.Config.Renderer != "" {
		rendererName := resolveRendererName(m)
		rendered, err := renderers.RenderWithRenderer(rendererName, msgs, tools, think)
		if err != nil {
			return "", err
		}
		return rendered, nil
	}

	var b bytes.Buffer
	thinkVal := false
	thinkLevel := ""
	if think != nil {
		thinkVal = think.Bool()
		thinkLevel = think.String()
	}
	if err := m.Template.Execute(&b, template.Values{Messages: msgs, Tools: tools, Think: thinkVal, ThinkLevel: thinkLevel, IsThinkSet: think != nil}); err != nil {
		return "", err
	}
	return b.String(), nil
}

func joinPromptSegments(segments []llm.PromptSegment) string {
	var sb strings.Builder
	for _, s := range segments {
		sb.WriteString(s.Text)
	}
	return sb.String()
}
