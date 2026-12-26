package middleware

import (
	"context"

	"github.com/ollama/ollama/api"
)

const maxWebSearchLoops = 10

// doFollowUpChat sends a non-streaming /api/chat request with the accumulated
// messages and tools so the model can continue after a web search result.
func doFollowUpChat(ctx context.Context, base api.ChatRequest, messages []api.Message, tools api.Tools) (api.ChatResponse, error) {
	stream := false
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return api.ChatResponse{}, err
	}
	var chatResponse api.ChatResponse
	request := base
	request.Messages = messages
	request.Stream = &stream
	request.Tools = tools
	if err := client.Chat(ctx, &request, func(response api.ChatResponse) error {
		KeepArgumentNumbers(response.Message)
		chatResponse = response
		return nil
	}); err != nil {
		return api.ChatResponse{}, err
	}
	return chatResponse, nil
}

// streamFollowUpChat streams the model response after a web search result.
func streamFollowUpChat(ctx context.Context, base api.ChatRequest, messages []api.Message, tools api.Tools, yield func(api.ChatResponse) error) error {
	stream := true
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	request := base
	request.Messages = messages
	request.Stream = &stream
	request.Tools = tools
	return client.Chat(ctx, &request, func(response api.ChatResponse) error {
		KeepArgumentNumbers(response.Message)
		return yield(response)
	})
}

func buildWebSearchAssistantMessage(response api.ChatResponse, webSearchCalls []api.ToolCall) api.Message {
	assistant := api.Message{
		Role:      "assistant",
		ToolCalls: webSearchCalls,
	}
	assistant.Content = response.Message.Content
	assistant.Thinking = response.Message.Thinking
	return assistant
}

// findWebSearchToolCalls returns every web_search call in order and whether
// the turn also contains other tools.
func findWebSearchToolCalls(toolCalls []api.ToolCall) ([]api.ToolCall, bool) {
	var webSearchCalls []api.ToolCall
	var hasOtherTools bool

	for _, toolCall := range toolCalls {
		if toolCall.Function.Name == "web_search" {
			webSearchCalls = append(webSearchCalls, toolCall)
			continue
		}
		hasOtherTools = true
	}

	return webSearchCalls, hasOtherTools
}

func extractQueryFromToolCall(toolCall *api.ToolCall) string {
	query, ok := toolCall.Function.Arguments.Get("query")
	if !ok {
		return ""
	}
	value, _ := query.(string)
	return value
}
