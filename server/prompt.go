package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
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

// sortParallelToolResults sorts tool results to match the calls they answer.
// APIs identify a result by its call ID and accept results in any order, but
// most prompt formats leave the ID out, so a model sees only their order. A
// call may be unanswered, but if an ID is missing, unknown or used twice, the
// results stay as sent.
func sortParallelToolResults(msgs []api.Message) {
	for i, msg := range msgs {
		position := make(map[string]int, len(msg.ToolCalls))
		for j, call := range msg.ToolCalls {
			if call.ID != "" {
				position[call.ID] = j
			}
		}
		if len(position) < 2 || len(position) != len(msg.ToolCalls) {
			continue
		}

		end, paired := i+1, true
		answered := make(map[string]bool, len(position))
		for ; end < len(msgs) && msgs[end].Role == "tool"; end++ {
			id := msgs[end].ToolCallID
			if answered[id] && msgs[end-1].ToolCallID == id {
				continue // another part of the same result
			}
			if _, ok := position[id]; !ok || answered[id] {
				paired = false
			}
			answered[id] = true
		}
		if !paired {
			continue
		}

		slices.SortStableFunc(msgs[i+1:end], func(a, b api.Message) int {
			return position[a.ToolCallID] - position[b.ToolCallID]
		})
	}
}

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
// It also returns segments if the model's renderer provides them.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, segments []llm.PromptSegment, _ error) {
	var system []api.Message

	// TODO: This is only a truncation heuristic; llama-server handles the
	// actual image/media inputs. Replace this with projector/model-aware media
	// token accounting so image history is neither over-packed nor over-trimmed.
	// Clip images are represented as 768 tokens, each an embedding.
	imageNumTokens := 768

	lastMsgIdx := len(msgs) - 1
	currMsgIdx := 0

	if truncate {
		// Start with all messages and remove from the front until it fits in context
		for i := 0; i <= lastMsgIdx; i++ {
			// Collect system messages from the portion we're about to skip
			system = make([]api.Message, 0)
			for j := range i {
				if msgs[j].Role == "system" {
					system = append(system, msgs[j])
				}
			}

			candidate := append(system, msgs[i:]...)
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

			ctxLen := len(s)
			if m.ProjectorPaths != nil {
				for _, msg := range msgs[i:] {
					ctxLen += imageNumTokens * len(msg.Images)
				}
			}

			if ctxLen <= opts.NumCtx {
				currMsgIdx = i
				break
			}

			// Must always include at least the last message
			if i == lastMsgIdx {
				currMsgIdx = lastMsgIdx
				break
			}
		}
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "truncated", len(msgs[currMsgIdx:]))
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", nil, nil, err
	}

	renderMsgs = append(system, renderMsgs[currMsgIdx:]...)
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

	segments, err = renderPromptSegments(m, renderMsgs, tools, think)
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
