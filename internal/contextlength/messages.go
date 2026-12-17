// Package contextlength defines the inference messages used to report context limits.
package contextlength

import (
	"regexp"
	"slices"
	"strings"
)

const (
	PromptTooLongMessage    = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"
	MLXInputLengthFormat    = "input length (%d tokens) exceeds the model's maximum context length (%d tokens)"
	Molmo3InputLengthFormat = "molmo3: " + MLXInputLengthFormat

	upstreamPromptLengthFormat = "The prompt is too long: %d, model maximum context length: %d"
	runnerRequestLengthFormat  = "request (%d tokens) exceeds the available context size (%d tokens), try increasing it"
)

var messagePatterns = []*regexp.Regexp{
	regexp.MustCompile(`^` + tokenCountPattern(upstreamPromptLengthFormat) + `(?: \(ref: [^()]+\))?$`),
	regexp.MustCompile(`^` + tokenCountPattern(runnerRequestLengthFormat) + `$`),
	regexp.MustCompile(`^` + tokenCountPattern(MLXInputLengthFormat) + `$`),
	regexp.MustCompile(`^` + tokenCountPattern(Molmo3InputLengthFormat) + `$`),
}

func tokenCountPattern(format string) string {
	return strings.ReplaceAll(regexp.QuoteMeta(format), "%d", "[0-9]+")
}

// Matches reports whether message is a known inference context-limit error.
func Matches(message string) bool {
	return message == PromptTooLongMessage ||
		slices.ContainsFunc(messagePatterns, func(pattern *regexp.Regexp) bool { return pattern.MatchString(message) })
}
