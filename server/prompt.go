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

type tokenizeFunc func(context.Context, string) ([]int, error)

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system messages
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, _ error) {
	var system []api.Message

	// TODO: This is only a truncation heuristic; llama-server handles the
	// actual image/media inputs. Replace this with projector/model-aware media
	// token accounting so image history is neither over-packed nor over-trimmed.
	// Clip images are represented as 768 tokens, each an embedding.
	imageNumTokens := 768

	lastMsgIdx := len(msgs) - 1
	currMsgIdx := 0

	if truncate {
		// systemBefore collects system messages from the portion we're about to skip
		systemBefore := func(i int) []api.Message {
			sys := make([]api.Message, 0)
			for j := range i {
				if msgs[j].Role == "system" {
					sys = append(sys, msgs[j])
				}
			}
			return sys
		}

		fits := func(i int) (bool, error) {
			p, err := renderPrompt(m, append(systemBefore(i), msgs[i:]...), tools, think)
			if err != nil {
				return false, err
			}

			s, err := tokenize(ctx, p)
			if err != nil {
				return false, err
			}

			ctxLen := len(s)
			if m.ProjectorPaths != nil {
				for _, msg := range msgs[i:] {
					ctxLen += imageNumTokens * len(msg.Images)
				}
			}

			return ctxLen <= opts.NumCtx, nil
		}

		var err error
		currMsgIdx, err = firstFittingIndex(lastMsgIdx, fits)
		if err != nil {
			return "", nil, err
		}

		system = systemBefore(currMsgIdx)
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "truncated", len(msgs[currMsgIdx:]))
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", nil, err
	}

	renderMsgs = append(system, renderMsgs[currMsgIdx:]...)
	if len(media) > 0 && m.IsMLX() && m.Config.Renderer == "inkling2" {
		prompt, offsets, err := renderers.RenderInkling2WithImages(renderMsgs, tools, think)
		if err != nil {
			return "", nil, err
		}
		for i := range media {
			media[i].TagOffsets = offsets[media[i].ID]
		}
		return prompt, media, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, err
	}

	return p, media, nil
}

// firstFittingIndex returns the smallest i in [0, last] for which fits(i)
// reports true, or last if none does (the last message is always kept). It
// matches a linear scan from 0 whenever the scan succeeds and the token count
// never grows as leading messages are dropped.
//
// Index 0 is checked first since an untruncated history is the common case,
// then the rest is binary searched. Probing an index the linear scan would
// have skipped can fail where the scan would not (templates and renderers may
// reject some suffixes), so if a probe errors the search is abandoned and the
// linear scan resumes from lo, the smallest index not yet proven too large.
// Indices the search skipped below the answer are never rendered, so a failure
// the linear scan would have hit there is not reported.
func firstFittingIndex(last int, fits func(int) (bool, error)) (int, error) {
	linear := func(from int) (int, error) {
		for i := from; i <= last; i++ {
			ok, err := fits(i)
			if err != nil {
				return 0, err
			}
			if ok || i == last {
				return i, nil
			}
		}
		return last, nil
	}

	ok, err := fits(0)
	if err != nil {
		return 0, err
	}
	if ok || last == 0 {
		return 0, nil
	}

	lo, hi := 1, last
	for lo < hi {
		mid := lo + (hi-lo)/2
		ok, err := fits(mid)
		if err != nil {
			return linear(lo)
		}
		if ok {
			hi = mid
		} else {
			lo = mid + 1
		}
	}

	if lo == last {
		// never probed, but the linear scan renders it and reports its error
		return linear(lo)
	}
	return lo, nil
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
