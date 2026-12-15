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
// latest message, its matching tool call and results, and 2) system messages.
// tokenTruncate indicates whether the runner can also truncate the rendered tokens.
func chatPrompt(ctx context.Context, m *Model, tokenize tokenizeFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, tokenTruncate bool, _ error) {
	var system []api.Message

	// TODO: This is only a truncation heuristic; llama-server handles the
	// actual image/media inputs. Replace this with projector/model-aware media
	// token accounting so image history is neither over-packed nor over-trimmed.
	// Clip images are represented as 768 tokens, each an embedding.
	imageNumTokens := 768

	currMsgIdx := 0

	if truncate {
		// Start with all messages and remove from the front until it fits in context
		cuts, lastToolResult := chatHistoryCutPoints(msgs)
		for _, i := range cuts {
			currMsgIdx = i
			// Collect system messages from the portion we're about to skip
			system = make([]api.Message, 0)
			for j := range i {
				if msgs[j].Role == "system" {
					system = append(system, msgs[j])
				}
			}

			p, err := renderPrompt(m, append(system, msgs[i:]...), tools, think)
			if err != nil {
				return "", nil, false, err
			}

			s, err := tokenize(ctx, p)
			if err != nil {
				return "", nil, false, err
			}

			ctxLen := len(s)
			if m.ProjectorPaths != nil {
				for _, msg := range msgs[i:] {
					ctxLen += imageNumTokens * len(msg.Images)
				}
			}

			if chatHistoryFits(ctxLen, opts.NumCtx, i <= lastToolResult) {
				break
			}
		}
		// Token-level truncation could split a tool exchange that survived the message cut.
		tokenTruncate = currMsgIdx > lastToolResult
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "truncated", currMsgIdx)
	}

	renderMsgs, media, err := imageTaggedMessages(m, msgs, currMsgIdx, false)
	if err != nil {
		return "", nil, false, err
	}

	renderMsgs = append(system, renderMsgs[currMsgIdx:]...)
	if len(media) > 0 && m.IsMLX() && m.Config.Renderer == "inkling2" {
		prompt, offsets, err := renderers.RenderInkling2WithImages(renderMsgs, tools, think)
		if err != nil {
			return "", nil, false, err
		}
		for i := range media {
			media[i].TagOffsets = offsets[media[i].ID]
		}
		return prompt, media, tokenTruncate, nil
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, false, err
	}

	return p, media, tokenTruncate, nil
}

// chatHistoryCutPoints returns suffix starts that keep each tool exchange intact.
// The final candidate retains the latest message and any tool history it needs.
func chatHistoryCutPoints(msgs []api.Message) (cuts []int, lastToolResult int) {
	lastResult := make([]int, len(msgs))
	calls := make(map[string]int)
	adjacentCall := -1
	lastToolResult = -1
	for i, msg := range msgs {
		switch msg.Role {
		case "assistant":
			adjacentCall = -1
			if len(msg.ToolCalls) > 0 {
				adjacentCall = i
			}
			for _, call := range msg.ToolCalls {
				if call.ID != "" {
					calls[call.ID] = i
				}
			}
		case "tool":
			lastToolResult = i
			call, ok := calls[msg.ToolCallID]
			if !ok {
				call = adjacentCall // native histories can omit IDs
			}
			if call >= 0 {
				lastResult[call] = i
			}
		case "system":
			// System instructions do not start a new tool exchange.
		default:
			adjacentCall = -1
		}
	}

	protectedThrough := -1
	for i := range msgs {
		if i > protectedThrough {
			cuts = append(cuts, i)
		}
		protectedThrough = max(protectedThrough, lastResult[i])
	}
	return cuts, lastToolResult
}

func chatHistoryFits(tokens, contextLength int, hasToolResults bool) bool {
	if hasToolResults {
		// Leave room for a potential BOS token and one generated token.
		return tokens <= contextLength-2
	}
	return tokens <= contextLength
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
