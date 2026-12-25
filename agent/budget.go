package agent

import "github.com/ollama/ollama/api"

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
	maxRunes := toolResultLimitRunes(b.contextWindow)
	budgetTokens := 0
	switch ceiling {
	case CeilingThreshold:
		budgetTokens = b.threshold
	case CeilingContextWindow:
		budgetTokens = b.contextWindow
	}

	if budgetTokens <= 0 {
		return toolMessageWithLimit(toolName, toolCallID, content, maxRunes)
	}

	msg := toolMessageWithLimit(toolName, toolCallID, content, maxRunes)
	projectedTokens := baseTokens + estimateMessagesTokens([]api.Message{msg})
	if projectedTokens < budgetTokens {
		return msg
	}

	maxRunes = min(maxRunes, availableToolRunes(toolName, toolCallID, budgetTokens-baseTokens))
	msg.Content = truncateToolResultContentTo(content, maxRunes)
	return msg
}

func availableToolRunes(toolName, toolCallID string, tokens int) int {
	overheadTokens := estimateMessagesTokens([]api.Message{{
		Role:       "tool",
		ToolName:   toolName,
		ToolCallID: toolCallID,
	}})
	// Leave room for the truncation marker in the next prompt.
	return max(0, tokens-overheadTokens-toolTruncationMarkerReserveTokens) * 4
}
