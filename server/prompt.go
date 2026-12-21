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

// chatMessagesFrom retains all system messages and the suffix at start.
// Give each render its own slice because templates can merge adjacent turns.
func chatMessagesFrom(msgs []api.Message, start int) []api.Message {
	var system []api.Message
	for _, msg := range msgs[:start] {
		if msg.Role == "system" {
			system = append(system, msg)
		}
	}
	return append(system, msgs[start:]...)
}

// plainChat restricts the fast path to alternating text turns with an
// optional leading system message and a final user query.
func plainChat(msgs []api.Message) bool {
	for i, msg := range msgs {
		if len(msg.Images) > 0 || len(msg.ToolCalls) > 0 || msg.Thinking != "" || msg.ToolName != "" || msg.ToolCallID != "" {
			return false
		}
		if i == 0 && msg.Role == "system" {
			continue
		}
		if msg.Role != "user" && msg.Role != "assistant" {
			return false
		}
		if i > 0 && msg.Role == msgs[i-1].Role {
			return false
		}
	}
	return len(msgs) > 0 && msgs[len(msgs)-1].Role == "user"
}

// chatHistoryStart finds the earliest fitting suffix, always keeping the
// last message. Only binary search when removing a turn cannot make the
// rendered prompt longer. Arbitrary templates can add conditional headers,
// so they need to try every cut in order.
func chatHistoryStart(msgs []api.Message, tools []api.Tool, limit int, independent func() bool, measure func(int) (int, error)) (int, error) {
	total, err := measure(0)
	if err != nil || total <= limit || len(msgs) == 1 {
		return 0, err
	}

	lo, hi := 1, len(msgs)-1
	probe := lo
	bisect := limit > 0 && len(msgs) > 2 && len(tools) == 0 && plainChat(msgs) && independent()
	if bisect {
		turns := len(msgs)
		if msgs[0].Role == "system" {
			// The system message stays, so start by dropping the first real turn.
			lo++
			turns--
		}
		// Estimate the cut from the mean turn size. This only selects a
		// probe. Always verify the fit with the full renderer and tokenizer.
		keep := int(int64(turns) * int64(limit) / int64(total))
		probe = min(hi, len(msgs)-keep)
	}

	for attempt := 0; lo <= hi; attempt++ {
		n, err := measure(probe)
		if err != nil {
			return 0, err
		}
		if n <= limit {
			hi = probe - 1
			probe = hi
		} else {
			lo = probe + 1
			probe = lo
		}
		// Check the estimate's neighbor first. If both fall on the same
		// side of the limit, bisect the remaining interval.
		if bisect && attempt > 0 {
			probe = lo + (hi-lo)/2
		}
	}
	return min(lo, len(msgs)-1), nil
}

// TODO: Replace the CLIP estimate with projector-aware media token counts.
const imageNumTokens = 768

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
// It also returns segments if the model's renderer provides them.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, segments []llm.PromptSegment, _ error) {
	currMsgIdx := 0
	if truncate && len(msgs) > 0 {
		independent := func() bool {
			switch m.Config.Renderer {
			case "":
				return m.Template.HasIndependentMessages()
			case "qwen3.5", "tev1":
				// An embedded tool response can shift the last query and
				// change which assistant turns include reasoning blocks.
				last := strings.TrimSpace(msgs[len(msgs)-1].Content)
				return !strings.HasPrefix(last, "<tool_response>")
			default:
				return false
			}
		}
		var dropped int
		measure := func(i int) (int, error) {
			candidate := chatMessagesFrom(msgs, i)
			p, segs, err := renderPromptWithSegments(m, candidate, tools, think)
			if err != nil {
				return 0, err
			}
			tokens, err := tokenize(ctx, p, segs)
			if err != nil {
				return 0, err
			}

			ctxLen := len(tokens)
			if m.ProjectorPaths != nil {
				ctxLen += imageNumTokens * countChatImages(msgs[i:])
			}
			if ctxLen <= opts.NumCtx || i == len(msgs)-1 {
				prompt, segments = p, segs
				dropped = len(msgs) - len(candidate)
			}
			return ctxLen, nil
		}
		var err error
		currMsgIdx, err = chatHistoryStart(msgs, tools, opts.NumCtx, independent, measure)
		if err != nil {
			return "", nil, nil, err
		}
		if dropped > 0 {
			slog.Debug("truncating input messages which exceed context length", "truncated", dropped)
		}
		// Only media needs another render with final image tags.
		if countChatImages(msgs[currMsgIdx:]) == 0 {
			return prompt, nil, segments, nil
		}
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", nil, nil, err
	}

	if currMsgIdx > 0 {
		renderMsgs = chatMessagesFrom(renderMsgs, currMsgIdx)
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

	prompt, segments, err = renderPromptWithSegments(m, renderMsgs, tools, think)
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
