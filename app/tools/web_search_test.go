//go:build windows || darwin

package tools

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestTruncateSearchResultsBoundsOversizedContent(t *testing.T) {
	// The reported failure: one result carried over 1 MB of content and
	// the follow-up request exceeded the model's context limit.
	result := &SearchResponse{Results: []SearchResult{
		{Title: "huge", URL: "https://example.com/huge", Content: strings.Repeat("x", 1_000_000)},
		{Title: "small", URL: "https://example.com/small", Content: "short snippet"},
	}}

	truncateSearchResults(result)

	got := result.Results[0].Content
	want := strings.Repeat("x", maxWebSearchContentRunes) + webSearchTruncationMarker
	if got != want {
		t.Fatalf("oversized content = %d runes, want %d runes plus marker", utf8.RuneCountInString(got), maxWebSearchContentRunes)
	}
	if result.Results[1].Content != "short snippet" {
		t.Fatalf("small content changed: %q", result.Results[1].Content)
	}
}

func TestTruncateSearchResultsKeepsMultibyteCharactersWhole(t *testing.T) {
	result := &SearchResponse{Results: []SearchResult{
		{Content: strings.Repeat("电", maxWebSearchContentRunes+100)},
	}}

	truncateSearchResults(result)

	got := result.Results[0].Content
	if !utf8.ValidString(got) {
		t.Fatalf("truncated content is not valid UTF-8: %q", got[len(got)-32:])
	}
	if n := utf8.RuneCountInString(got); n != maxWebSearchContentRunes+utf8.RuneCountInString(webSearchTruncationMarker) {
		t.Fatalf("truncated content = %d runes, want limit plus marker", n)
	}
}

func TestTruncateSearchResultsCapsResultCount(t *testing.T) {
	result := &SearchResponse{}
	for range maxWebSearchResults + 5 {
		result.Results = append(result.Results, SearchResult{Content: "snippet"})
	}

	truncateSearchResults(result)

	if len(result.Results) != maxWebSearchResults {
		t.Fatalf("results = %d, want %d", len(result.Results), maxWebSearchResults)
	}
}
