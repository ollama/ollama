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

// FitToolResult counts baseTokens as history already used before this result.
func (b PromptBudget) FitToolResult(toolName, toolCallID, content string, baseTokens int, ceiling BudgetCeiling) api.Message {
	maxRunes := maxToolResultRunes
	if limit := smallContextToolResultLimitRunes(b.contextWindow); limit > 0 {
		maxRunes = min(maxRunes, limit)
	}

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

	overheadTokens := estimateMessagesTokens([]api.Message{{
		Role:       "tool",
		ToolName:   toolName,
		ToolCallID: toolCallID,
	}})
	// Leave room for the truncation marker in the next prompt.
	availableRunes := (budgetTokens - baseTokens - overheadTokens - toolTruncationMarkerReserveTokens) * 4
	maxRunes = min(maxRunes, max(0, availableRunes))
	msg.Content = truncateToolResultContentTo(content, maxRunes)
	return msg
}
