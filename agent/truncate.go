package agent

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

func toolMessageWithLimit(toolName, toolCallID, content string, maxRunes int) api.Message {
	return api.Message{
		Role:       "tool",
		Content:    truncateToolResultContentTo(content, maxRunes),
		ToolName:   toolName,
		ToolCallID: toolCallID,
	}
}

func toolResultLimitRunes(contextWindow int) int {
	switch {
	case contextWindow > 0 && contextWindow <= tinyContextToolResultTokenWindow:
		return tinyContextToolResultRunes
	case contextWindow > 0 && contextWindow <= smallContextToolResultTokenWindow:
		return smallContextToolResultRunes
	default:
		return maxToolResultRunes
	}
}

func toolMessage(toolName, toolCallID, content string) api.Message {
	return toolMessageWithLimit(toolName, toolCallID, content, maxToolResultRunes)
}

func sanitizeMessageForRun(msg api.Message) api.Message {
	if msg.Role == "tool" {
		msg.Content = truncateToolResultContent(msg.Content)
	}
	return msg
}

func sanitizeMessagesForRequest(messages []api.Message) []api.Message {
	if len(messages) == 0 {
		return nil
	}
	sanitized := make([]api.Message, len(messages))
	for i, msg := range messages {
		sanitized[i] = sanitizeMessageForRun(msg)
	}
	return sanitized
}

func truncateToolResultContent(content string) string {
	return truncateToolResultContentTo(content, maxToolResultRunes)
}

func truncateToolResultContentTo(content string, maxRunes int) string {
	return Truncate(content, TruncateConfig{
		MaxRunes:           maxRunes,
		HeadTail:           true,
		HeadPct:            75,
		Label:              "tool output",
		Hint:               "Use a narrower command, line range, or search query if more detail is needed.",
		FullOmissionPrefix: toolOutputFullOmissionPrefix,
	})
}

type TruncateConfig struct {
	MaxRunes           int // rune limit; <= 0 means full omission
	HeadTail           bool
	HeadPct            int // percentage of MaxRunes for head (e.g. 75); tail gets the rest
	Label              string
	Hint               string // guidance text appended to marker (optional)
	FullOmissionPrefix string // marker prefix when MaxRunes <= 0
}

func Truncate(content string, cfg TruncateConfig) string {
	if cfg.MaxRunes > 0 && len(content) <= cfg.MaxRunes {
		return content
	}

	total := utf8.RuneCountInString(content)
	if cfg.MaxRunes <= 0 {
		return fmt.Sprintf("%s omitted ~%d tokens.%s]", cfg.FullOmissionPrefix, ApproximateTokens(total), truncHint(cfg.Hint))
	}
	if total <= cfg.MaxRunes {
		return content
	}

	head := cfg.MaxRunes
	if cfg.HeadTail {
		head = cfg.MaxRunes * cfg.HeadPct / 100
	}
	tail := cfg.MaxRunes - head
	marker := TruncMarker(cfg.Label, head, tail, total-cfg.MaxRunes, cfg.HeadTail, cfg.Hint)

	// Find the two cuts without allocating a []rune for the entire tool result.
	left, right := 0, len(content)
	for range head {
		_, n := utf8.DecodeRuneInString(content[left:])
		left += n
	}
	for range tail {
		_, n := utf8.DecodeLastRuneInString(content[:right])
		right -= n
	}
	return truncatedPart(content[:left]) + marker + truncatedPart(content[right:])
}

// Truncation replaces each invalid UTF-8 byte with its own replacement rune.
func truncatedPart(s string) string {
	if utf8.ValidString(s) {
		return s
	}
	return string([]rune(s))
}

func truncHint(hint string) string {
	hint = strings.TrimSpace(hint)
	if hint == "" {
		return ""
	}
	if !strings.HasSuffix(hint, ".") {
		hint += "."
	}

	return " " + hint
}

func TruncMarker(label string, head, tail, omitted int, headTail bool, hint string) string {
	var b strings.Builder
	b.WriteString("\n\n[")
	b.WriteString(label)
	b.WriteString(" truncated: ")
	if headTail {
		fmt.Fprintf(&b, "showing first ~%d tokens and last ~%d tokens; ", ApproximateTokens(head), ApproximateTokens(tail))
	} else {
		fmt.Fprintf(&b, "showing first ~%d tokens; ", ApproximateTokens(head))
	}
	fmt.Fprintf(&b, "omitted ~%d tokens.%s]", ApproximateTokens(omitted), truncHint(hint))
	if headTail {
		b.WriteString("\n\n")
	}
	return b.String()
}

func toolOutputFullyOmitted(content string) bool {
	return strings.HasPrefix(content, toolOutputFullOmissionPrefix)
}

// ApproximateTokens is a sizing estimate from character count.
func ApproximateTokens(n int) int {
	if n <= 0 {
		return 0
	}
	return max(1, (n+3)/4)
}
