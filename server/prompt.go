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

func generatePromptFits(m *Model, opts *api.Options, tokens int, msgs []api.Message) bool {
	if m.ProjectorPaths != nil {
		tokens += 768 * countChatImages(msgs)
	}
	return tokens <= opts.NumCtx
}

// Only /api/generate still preflights model examples before assembling
// a raw completion. Chat renders the full history and lets the runner check it.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (string, []llm.MediaData, []llm.PromptSegment, error) {
	if truncate {
		for i := range msgs {
			candidate := chatMessagesFrom(msgs, i)
			segs, err := renderPromptSegments(m, candidate, tools, think)
			if err != nil {
				return "", nil, nil, err
			}
			var p string
			if segs != nil {
				p = joinPromptSegments(segs)
			} else if p, err = renderPrompt(m, candidate, tools, think); err != nil {
				return "", nil, nil, err
			}

			s, err := tokenize(ctx, p, segs)
			if err != nil {
				return "", nil, nil, err
			}

			if generatePromptFits(m, opts, len(s), msgs[i:]) || i == len(msgs)-1 {
				// A template can merge adjacent messages in candidate.
				msgs = chatMessagesFrom(msgs, i)
				break
			}
		}
	}
	return renderChatPrompt(m, msgs, tools, think)
}

func renderChatPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, []llm.MediaData, []llm.PromptSegment, error) {
	renderMsgs, media, err := imageTaggedMessages(m, msgs, 0, false)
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

	segments, err := renderPromptSegments(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, err
	}
	if segments != nil {
		return joinPromptSegments(segments), media, segments, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, err
	}

	return p, media, nil, nil
}

// renderPromptSegments returns nil unless the model's renderer provides
// segments.
func renderPromptSegments(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) ([]llm.PromptSegment, error) {
	if m.Config.Renderer == "" {
		return nil, nil
	}
	rendered, err := renderers.RenderSegmentsWithRenderer(resolveRendererName(m), msgs, tools, think)
	if err != nil || rendered == nil {
		return nil, err
	}
	segments := make([]llm.PromptSegment, len(rendered))
	for i, s := range rendered {
		segments[i] = llm.PromptSegment{Text: s.Text, Content: s.Content}
	}
	return segments, nil
}

func imageTaggedMessages(m *Model, msgs []api.Message, start int, clearImages bool) ([]api.Message, []llm.MediaData, error) {
	renderMsgs := slices.Clone(msgs)
	var media []llm.MediaData

	for cnt, msg := range renderMsgs[start:] {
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
			renderMsgs[start+cnt].Content = prefix + prompt
		}
		if clearImages {
			renderMsgs[start+cnt].Images = nil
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
