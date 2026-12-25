package tools

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	internalcloud "github.com/ollama/ollama/internal/cloud"
)

const (
	maxWebFetchContentRunes = 60_000
	webSearchTimeout        = 15 * time.Second
	webFetchTimeout         = 30 * time.Second
)

var ErrWebAuthRequired = errors.New("Not authenticated. Run `ollama signin` and try again.")

type WebSearch struct{ Client *api.Client }

func (w *WebSearch) Name() string {
	return "web_search"
}

func (w *WebSearch) Description() string {
	return "Search the web for current information that may not be in the model's training data."
}

func (w *WebSearch) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("query", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The search query to look up on the web.",
	})
	return api.ToolFunction{
		Name:        w.Name(),
		Description: w.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"query"},
		},
	}
}

func (w *WebSearch) RequiresApproval(map[string]any, string) bool {
	return true
}

func (w *WebSearch) ApprovalScopeIn(map[string]any, string) string {
	return w.Name()
}

func (w *WebSearch) Execute(ctx context.Context, _ agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	if internalcloud.Disabled() {
		return agent.ToolResult{}, errors.New(internalcloud.DisabledError("web search is unavailable"))
	}
	query, err := agent.RequiredStringArg(args, "query")
	if err != nil {
		return agent.ToolResult{}, err
	}

	client := w.Client
	if client == nil {
		client, err = api.ClientFromEnvironment()
		if err != nil {
			return agent.ToolResult{}, err
		}
	}

	ctx, cancel := context.WithTimeout(ctx, webSearchTimeout)
	defer cancel()

	searchResp, err := client.WebSearchExperimental(ctx, &api.WebSearchRequest{Query: query, MaxResults: 5})
	if err != nil {
		var authErr api.AuthorizationError
		if errors.As(err, &authErr) {
			return agent.ToolResult{}, ErrWebAuthRequired
		}
		return agent.ToolResult{}, err
	}
	if len(searchResp.Results) == 0 {
		return agent.ToolResult{Content: "No results found for query: " + query}, nil
	}

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Search results for: %s\n\n", query))
	for i, result := range searchResp.Results {
		sb.WriteString(fmt.Sprintf("%d. %s\n", i+1, result.Title))
		sb.WriteString(fmt.Sprintf("   URL: %s\n", result.URL))
		if result.Content != "" {
			content := []rune(result.Content)
			if len(content) > 300 {
				content = append(content[:300], []rune("...")...)
			}
			sb.WriteString(fmt.Sprintf("   %s\n", string(content)))
		}
		sb.WriteByte('\n')
	}
	return agent.ToolResult{Content: sb.String()}, nil
}

type WebFetch struct{ Client *api.Client }

func (w *WebFetch) Name() string {
	return "web_fetch"
}

func (w *WebFetch) Description() string {
	return "Fetch and extract text content from a web page."
}

func (w *WebFetch) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("url", api.ToolProperty{
		Type:        api.PropertyType{"string"},
		Description: "The URL to fetch and extract content from.",
	})
	return api.ToolFunction{
		Name:        w.Name(),
		Description: w.Description(),
		Parameters: api.ToolFunctionParameters{
			Type:       "object",
			Properties: props,
			Required:   []string{"url"},
		},
	}
}

func (w *WebFetch) RequiresApproval(map[string]any, string) bool {
	return true
}

func (w *WebFetch) ApprovalScopeIn(map[string]any, string) string {
	return w.Name()
}

func (w *WebFetch) Execute(ctx context.Context, _ agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	if internalcloud.Disabled() {
		return agent.ToolResult{}, errors.New(internalcloud.DisabledError("web fetch is unavailable"))
	}
	urlStr, err := agent.RequiredStringArg(args, "url")
	if err != nil {
		return agent.ToolResult{}, err
	}
	parsed, err := url.Parse(urlStr)
	if err != nil {
		return agent.ToolResult{}, fmt.Errorf("invalid URL: %w", err)
	}
	if scheme := strings.ToLower(parsed.Scheme); scheme != "http" && scheme != "https" {
		return agent.ToolResult{}, fmt.Errorf("unsupported URL scheme %q: only http and https are allowed", parsed.Scheme)
	}

	client := w.Client
	if client == nil {
		client, err = api.ClientFromEnvironment()
		if err != nil {
			return agent.ToolResult{}, err
		}
	}

	ctx, cancel := context.WithTimeout(ctx, webFetchTimeout)
	defer cancel()

	fetchResp, err := client.WebFetchExperimental(ctx, &api.WebFetchRequest{URL: urlStr})
	if err != nil {
		var authErr api.AuthorizationError
		if errors.As(err, &authErr) {
			return agent.ToolResult{}, ErrWebAuthRequired
		}
		return agent.ToolResult{}, err
	}

	var sb strings.Builder
	if fetchResp.Title != "" {
		sb.WriteString(fmt.Sprintf("Title: %s\n\n", fetchResp.Title))
	}
	if fetchResp.Content != "" {
		sb.WriteString("Content:\n")
		sb.WriteString(truncateWebFetchContent(fetchResp.Content))
	} else {
		sb.WriteString("No content could be extracted from the page.")
	}
	return agent.ToolResult{Content: sb.String()}, nil
}

func truncateWebFetchContent(content string) string {
	return agent.Truncate(content, agent.TruncateConfig{
		MaxRunes: maxWebFetchContentRunes,
		Label:    "tool output",
		Hint:     "Use a narrower request or search query if more detail is needed.",
	})
}
