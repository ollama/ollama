//go:build windows || darwin

package ui

import (
	"archive/zip"
	"bytes"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/store"
)

func makeTestDOCX(t *testing.T, documentXML string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("word/document.xml")
	if err != nil {
		t.Fatalf("create document.xml: %v", err)
	}
	if _, err := w.Write([]byte(documentXML)); err != nil {
		t.Fatalf("write document.xml: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("close docx archive: %v", err)
	}
	return buf.Bytes()
}

const testDocumentXML = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Project plan: launch moves to March 3.</w:t></w:r></w:p>
    <w:p><w:r><w:t>Budget is 12,000 USD.</w:t></w:r></w:p>
  </w:body>
</w:document>`

func TestConvertBytesToTextDOCX(t *testing.T) {
	data := makeTestDOCX(t, testDocumentXML)

	got := convertBytesToText(data, "plan.docx")
	if strings.Contains(got, "[Binary file") || strings.Contains(got, "[DOCX file") {
		t.Fatalf("expected extracted DOCX text, got placeholder: %q", got)
	}
	for _, want := range []string{
		"Project plan: launch moves to March 3.",
		"Budget is 12,000 USD.",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("extracted DOCX text %q does not contain %q", got, want)
		}
	}
}

func TestBuildChatRequestDOCXAttachment(t *testing.T) {
	data := makeTestDOCX(t, testDocumentXML)
	chat := &store.Chat{
		Messages: []store.Message{
			{
				Role:    "user",
				Content: "When does the launch move to?",
				Attachments: []store.File{
					{Filename: "plan.docx", Data: data},
				},
			},
		},
	}

	s := &Server{}
	req, err := s.buildChatRequest(chat, "test-model", nil, nil)
	if err != nil {
		t.Fatalf("buildChatRequest: %v", err)
	}
	if len(req.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(req.Messages))
	}
	got := req.Messages[0].Content
	if strings.Contains(got, "[Binary file") || strings.Contains(got, "[DOCX file") {
		t.Fatalf("expected DOCX attachment text in chat request, got placeholder: %q", got)
	}
	if !strings.Contains(got, "Budget is 12,000 USD.") {
		t.Fatalf("chat request content %q does not contain DOCX text", got)
	}
	if !strings.Contains(got, "--- File: plan.docx ---") || !strings.Contains(got, "--- End of plan.docx ---") {
		t.Fatalf("chat request content %q is missing file markers", got)
	}
}
