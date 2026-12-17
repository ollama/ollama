//go:build harmonyos && harmony_ark

package llm

import "context"

// NativeChatTokenCount asks the X90 worker for the length of its actual input.
// Earlier protocol 1 workers return the rendered template instead.
func NativeChatTokenCount(ctx context.Context, r LlamaServer, req ChatRequest) (int, error) {
	var prompt string
	if s, ok := r.(*x90Server); ok {
		messages, err := x90Messages(req)
		if err != nil {
			return 0, err
		}
		effort := x90Effort(req.Think)
		var n int
		var prepID uint64
		err = s.exchange(ctx, x90PreparePayload(messages, effort), func(reply x90Reply) (bool, error) {
			if reply.Type != "text" || reply.PromptTokens < 0 {
				return false, errX90Protocol
			}
			if reply.PromptTokens > 0 {
				n = reply.PromptTokens
				prepID = reply.PreparedID
			} else if reply.Text != nil {
				prompt = *reply.Text
			} else {
				return false, errX90Protocol
			}
			return true, nil
		})
		if err == nil && n > 0 && prepID > 0 {
			x90StorePrepared(s, x90MessagesDigest(effort, messages), prepID)
		}
		if err != nil || n > 0 {
			return n, err
		}
	} else {
		var err error
		prompt, err = r.ApplyChatTemplate(ctx, req)
		if err != nil {
			return 0, err
		}
	}
	ids, err := r.Tokenize(ctx, prompt)
	return len(ids), err
}
