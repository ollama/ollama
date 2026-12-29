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

	truncateSearchResults(result, maxWebSearchResults)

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

	truncateSearchResults(result, maxWebSearchResults)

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

	truncateSearchResults(result, maxWebSearchResults)

	if len(result.Results) != maxWebSearchResults {
		t.Fatalf("results = %d, want %d", len(result.Results), maxWebSearchResults)
	}
}

func TestTruncateSearchResultsCapsToRequestedCount(t *testing.T) {
	// The API may return more than max_results asked for; only the
	// requested number should reach the model.
	result := &SearchResponse{}
	for range 8 {
		result.Results = append(result.Results, SearchResult{Content: "snippet"})
	}

	truncateSearchResults(result, 3)

	if len(result.Results) != 3 {
		t.Fatalf("results = %d, want 3", len(result.Results))
	}
}

func TestTruncateStringKeepsMultibyteCharactersWhole(t *testing.T) {
	got := truncateString(strings.Repeat("电", 500), 400)
	if !utf8.ValidString(got) || utf8.RuneCountInString(got) != 400 {
		t.Fatalf("truncateString = %d runes, valid UTF-8: %v", utf8.RuneCountInString(got), utf8.ValidString(got))
	}
	if got := truncateString("short", 400); got != "short" {
		t.Fatalf("truncateString changed short input: %q", got)
	}
}
