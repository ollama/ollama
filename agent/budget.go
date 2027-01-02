package agent

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

type BudgetCeiling int

const (
	// Use the compaction threshold before appending a tool result.
	CeilingThreshold BudgetCeiling = iota
	// Use the full window when refitting results after compaction.
	CeilingContextWindow
)

// PromptBudget estimates the whole prompt. A zero window disables token ceilings.
// Tool results still have a rune cap.
type PromptBudget struct {
	contextWindow int
	threshold     int
	systemPrompt  string
	tools         api.Tools
	format        string
}

func NewPromptBudget(contextWindow int, thresholdFraction float64, systemPrompt string, tools api.Tools, format string) PromptBudget {
	if contextWindow <= 0 {
		return PromptBudget{systemPrompt: systemPrompt, tools: tools, format: format}
	}
	threshold := int(float64(contextWindow) * thresholdFraction)
	return PromptBudget{contextWindow: contextWindow, threshold: threshold, systemPrompt: systemPrompt, tools: tools, format: format}
}

func (b PromptBudget) ContextWindow() int { return b.contextWindow }

func (b PromptBudget) Threshold() int { return b.threshold }

func (b PromptBudget) Estimate(messages []api.Message) int {
	return estimatePromptTokens(b.systemPrompt, messages, b.tools, b.format)
}

// Estimate before execution so a tool can retain output that won't fit.
func (b PromptBudget) previewLimit(toolName, toolCallID string, baseTokens int) int {
	limit := toolResultLimitRunes(b.contextWindow)
	if b.threshold > 0 {
		if room := availableToolRunes(toolName, toolCallID, b.threshold-baseTokens); room > 0 {
			limit = min(limit, room)
		}
	}
	return limit
}

// FitToolResult counts baseTokens as history already used before this result.
func (b PromptBudget) FitToolResult(toolName, toolCallID, content string, baseTokens int, ceiling BudgetCeiling) api.Message {
	msg, _ := b.fitToolResult(toolName, toolCallID, content, baseTokens, ceiling)
	return msg
}

// Return the cost too, so later tools in the batch see the same budget.
func (b PromptBudget) fitToolResult(toolName, toolCallID, content string, baseTokens int, ceiling BudgetCeiling) (api.Message, int) {
	maxRunes := toolResultLimitRunes(b.contextWindow)
	budgetTokens := 0
	switch ceiling {
	case CeilingThreshold:
		budgetTokens = b.threshold
	case CeilingContextWindow:
		budgetTokens = b.contextWindow
	}
	if budgetTokens <= 0 {
		return toolMessageWithLimit(toolName, toolCallID, content, maxRunes), 0
	}

	remaining := budgetTokens - baseTokens
	msg := api.Message{Role: "tool", ToolName: toolName, ToolCallID: toolCallID, Content: content}
	runes := []rune(content)
	if len(runes) > maxRunes {
		msg.Content = renderTruncation(runes, toolResultConfig(maxRunes))
	}
	if cost := toolResultTokens(msg); cost < remaining {
		return msg, cost
	}

	// Escaping can expand a preview beyond the space reserved for plain text.
	// Refit from the original runes so we never truncate a truncation marker.
	limit := min(maxRunes, max(0, len(runes)-1), availableToolRunes(toolName, toolCallID, remaining))
	for {
		msg.Content = renderTruncation(runes, toolResultConfig(limit))
		cost := toolResultTokens(msg)
		if limit == 0 || cost < remaining {
			return msg, cost
		}
		limit = max(limit/2, limit-4*(cost-remaining+1))
	}
}

// Estimate the serialized message and its separating comma, as in estimatePromptTokens.
func toolResultTokens(msg api.Message) int {
	// A rune-capped preview can still exceed the global limit by its marker.
	if len(msg.Content) > maxToolResultRunes {
		msg = sanitizeMessageForRun(msg)
	}
	data, _ := json.Marshal(msg) // Only the four string fields are set.
	return ApproximateTokens(utf8.RuneCount(data) + 1)
}

func availableToolRunes(toolName, toolCallID string, tokens int) int {
	overheadTokens := toolResultTokens(api.Message{Role: "tool", ToolName: toolName, ToolCallID: toolCallID})
	// Leave room for the truncation marker in the next prompt.
	return max(0, tokens-overheadTokens-toolTruncationMarkerReserveTokens) * 4
}
