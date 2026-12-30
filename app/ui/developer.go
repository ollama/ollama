//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"time"

	"github.com/ollama/ollama/api"
)

// Stats are how a reply went, for developer mode. A reply that used tools took
// several requests, and these are of all of them. The millisecond fields keep
// chats saved before the nanosecond durations were added; new durations are
// kept exact so rates match the CLI.
type Stats struct {
	Requests int `json:"requests"`
	// Reason is why the last one stopped, as the API says it.
	Reason         string        `json:"reason,omitempty"`
	Prompt         int           `json:"prompt,omitempty"`
	Cached         int           `json:"cached,omitempty"`
	Reply          int           `json:"reply,omitempty"`
	Load           int64         `json:"load,omitempty"`
	PromptTime     int64         `json:"promptTime,omitempty"`
	ReplyTime      int64         `json:"replyTime,omitempty"`
	Total          int64         `json:"total,omitempty"`
	PromptDuration time.Duration `json:"promptDuration,omitempty"`
	ReplyDuration  time.Duration `json:"replyDuration,omitempty"`
	FirstToken     time.Duration `json:"firstToken,omitempty"`
}

func (s *Stats) add(m *api.Metrics, firstToken time.Duration) {
	s.Requests++
	s.Prompt += m.PromptEvalCount
	if m.PromptEvalCachedCount != nil {
		s.Cached += *m.PromptEvalCachedCount
	}
	s.Reply += m.EvalCount
	s.Load += m.LoadDuration.Milliseconds()
	s.PromptTime += m.PromptEvalDuration.Milliseconds()
	s.ReplyTime += m.EvalDuration.Milliseconds()
	s.Total += m.TotalDuration.Milliseconds()
	s.PromptDuration += m.PromptEvalDuration
	s.ReplyDuration += m.EvalDuration
	if firstToken > 0 && s.FirstToken == 0 {
		s.FirstToken = firstToken
	}
}

// request is the request one of the person's messages began a reply with, or the
// last one for the reply an end block closes. It's made from the chat's history,
// as the model would be sent it now: with these prefs, today's instructions, and
// as much of long outputs as is kept.
func (cs *chats) request(ctx context.Context, id, block string, p Prefs) (*api.ChatRequest, error) {
	cs.mu.Lock()
	v := cs.views[id]
	at := -1
	if v != nil {
		at = v.at(block)
	}
	if at < 0 {
		cs.mu.Unlock()
		return nil, errors.New("that message isn't there anymore")
	}
	if v.blocks[at].Kind == "user" {
		at++
	}
	c := v.info
	if n := slices.IndexFunc(v.blocks[at:], func(b Block) bool { return b.Kind == "end" }); n >= 0 {
		c.Model = cmp.Or(v.blocks[at+n].Model, c.Model)
	}
	blocks := slices.Clone(v.blocks[:at])
	for i, b := range slices.Backward(blocks) {
		if b.Kind == "user" {
			blocks[i].missed = false
			break
		}
	}
	kept := toChat(c, blocks)
	cs.mu.Unlock()

	s, opts, err := cs.setUp(ctx, c, keeper{cs, v, &turn{p: p}})
	if err != nil {
		return nil, err
	}
	req := &api.ChatRequest{Model: opts.Model, Think: opts.Think, Options: map[string]any{}}
	if s.Tools != nil {
		req.Tools = s.Tools.Tools()
	}
	messages := recalled(earlier(kept.Messages), req.Tools)
	// It ends with what the reply answers.
	for n := len(messages) - 1; n >= 0 && messages[n].Role == "assistant" && len(messages[n].ToolCalls) == 0; n-- {
		messages = messages[:n]
	}
	for i := range messages {
		messages[i].Images = onWhite(messages[i].Images)
	}
	req.Messages = messages
	if opts.SystemPrompt != "" {
		req.Messages = append([]api.Message{{Role: "system", Content: opts.SystemPrompt}}, messages...)
	}
	return req, nil
}
