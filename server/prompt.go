package server

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	"log/slog"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/nemochonk"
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

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
// It also returns segments if the model's renderer provides them.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, segments []llm.PromptSegment, _ error) {
	var system []api.Message

	currMsgIdx := 0

	if truncate {
		imageTokens := nemoChonkImageTokens(m, msgs)
		visionTurns := len(imageTokens) > 0
		// Start with all messages and remove from the front until it fits in context
		for i := range msgs {
			if visionTurns && i > 0 {
				// OpenAI content parts arrive as consecutive messages. Keep
				// the whole user turn, including its tool calls and results.
				imageTokens = imageTokens[len(msgs[i-1].Images):]
				if msgs[i].Role != "user" || msgs[i-1].Role == "user" {
					continue
				}
			}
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
			var mediaTokens int
			if segs != nil {
				mediaTokens = countImageTags(segs, imageTokens)
				p = joinPromptSegments(segs)
			} else if p, err = renderPrompt(m, candidate, tools, think); err != nil {
				return "", nil, nil, err
			}

			s, err := tokenize(ctx, p, segs)
			if err != nil {
				return "", nil, nil, err
			}

			if !visionTurns && m.ProjectorPaths != nil {
				for _, msg := range msgs[i:] {
					mediaTokens += defaultImageTokens * len(msg.Images)
				}
			}

			// Always keep at least the latest candidate, even if oversized.
			currMsgIdx = i
			if len(s)+mediaTokens <= opts.NumCtx {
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
		setTagOffsets(media, segments)
		return joinPromptSegments(segments), media, segments, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, nil, err
	}

	return p, media, nil, nil
}

// Fallback for projectors without model-specific token accounting.
const defaultImageTokens = 768

// Read each image header once. The renderer numbers images from zero in
// every candidate, so dropping a message also drops its prefix of this slice.
func nemoChonkImageTokens(m *Model, msgs []api.Message) []int {
	if m.Config.Renderer != "nemochonk" {
		return nil
	}
	var md ggufMetadata
	if len(m.projectorMetadata) > 0 {
		md = m.projectorMetadata[0]
	}
	cfg := nemochonk.VisionConfig{
		Patch:        cmp.Or(int(md.Int("vision.patch_size")), 14),
		Merge:        cmp.Or(int(md.Int("vision.spatial_merge_size")), 2),
		MaxImageSize: cmp.Or(int(md.Int("vision.preproc_image_size")), 1540),
	}
	var tokens []int
	for _, msg := range msgs {
		for _, data := range msg.Images {
			n := defaultImageTokens
			if size, _, err := image.DecodeConfig(bytes.NewReader(data)); err == nil {
				rows, cols := cfg.ImageGrid(size.Width, size.Height)
				// A row ends in either an image break or the final image end.
				n = rows * (cols + 1)
			}
			tokens = append(tokens, n)
		}
	}
	return tokens
}

// Replace markup tags in the temporary counting prompt with their token
// cost. Literal tags in content remain text, and a repeated image counts
// once per occurrence. The final prompt is rendered separately.
func countImageTags(segments []llm.PromptSegment, imageTokens []int) int {
	total := 0
	for id, tokens := range imageTokens {
		tag := fmt.Sprintf("[img-%d]", id)
		for i, seg := range segments {
			if seg.Content {
				continue
			}
			if n := strings.Count(seg.Text, tag); n > 0 {
				total += tokens * n
				segments[i].Text = strings.ReplaceAll(seg.Text, tag, "")
				if segments[i].Text == "" {
					// An image-only segment contributes zero text tokens.
					// Keep that boundary explicit so the tokenizer cannot
					// merge the text on either side of the image.
					segments[i].Tokens = []int{}
				}
			}
		}
	}
	return total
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

// setTagOffsets records where the markup has each attachment's tag, since
// message text can spell the same tags.
func setTagOffsets(media []llm.MediaData, segments []llm.PromptSegment) {
	for i := range media {
		tag := fmt.Sprintf("[img-%d]", media[i].ID)
		offset := 0
		for _, s := range segments {
			for at := 0; !s.Content; at += len(tag) {
				n := strings.Index(s.Text[at:], tag)
				if n < 0 {
					break
				}
				at += n
				media[i].TagOffsets = append(media[i].TagOffsets, offset+at)
			}
			offset += len(s.Text)
		}
	}
}

func joinPromptSegments(segments []llm.PromptSegment) string {
	var sb strings.Builder
	for _, s := range segments {
		sb.WriteString(s.Text)
	}
	return sb.String()
}
