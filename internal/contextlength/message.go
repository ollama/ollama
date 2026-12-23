// Package contextlength defines the native chat error message for an oversized prompt.
package contextlength

import (
	"fmt"
	"regexp"
)

const (
	Message = "The prompt is too long"
	Code    = "context_length_exceeded"

	legacyPromptMessage = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"
)

func WithCounts(tokens, limit int) string {
	return fmt.Sprintf("%s: %d, model maximum context length: %d", Message, tokens, limit)
}

var messagePatterns = []*regexp.Regexp{
	regexp.MustCompile("^" + Message + `: [0-9]+, model maximum context length: [0-9]+(?: \(ref: .+\))?$`),
	regexp.MustCompile("^" + Message + `: exceeded max context length by (?:at least )?[0-9]+ tokens(?: \(ref: .+\))?$`),
	regexp.MustCompile(`^request \([0-9]+ tokens\) exceeds the available context size \([0-9]+ tokens\), try increasing it$`),
	regexp.MustCompile(`^(?:molmo3: )?input length \([0-9]+ tokens\) exceeds the model's maximum context length \([0-9]+ tokens\)$`),
	regexp.MustCompile(`^Inkling2 image [0-9]+ × [0-9]+ exceeds the remaining context$`),
}

func IsMessage(message string) bool {
	if message == Message || message == legacyPromptMessage {
		return true
	}
	for _, pattern := range messagePatterns {
		if pattern.MatchString(message) {
			return true
		}
	}
	return false
}
