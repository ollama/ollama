package parsers

import "testing"

func TestGlmOcrParserInitStartsNewDocument(t *testing.T) {
	var p GlmOcrParser
	p.Init(nil, nil, nil)
	if _, _, _, err := p.Add("first page <tool_", false); err != nil {
		t.Fatal(err)
	}

	p.Init(nil, nil, nil)
	content, _, _, err := p.Add("second page", true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "second page" {
		t.Fatalf("unexpected content after reinitialization: %q", content)
	}
}
