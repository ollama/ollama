//go:build windows || darwin

package ui

import (
	"archive/zip"
	"bytes"
	"strings"
	"testing"
)

func makeTestDOCX(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("create zip entry %s: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("write zip entry %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("close zip: %v", err)
	}
	return buf.Bytes()
}

func TestConvertBytesToTextDOCX(t *testing.T) {
	t.Run("extracts paragraphs runs tabs and breaks", func(t *testing.T) {
		docXML := `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t>Project plan: </w:t></w:r>
      <w:r><w:t>launch moves to March 3.</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Budget</w:t><w:tab/><w:t>12,000 USD</w:t><w:br/><w:t>Approved</w:t></w:r>
    </w:p>
    <w:p>
      <w:del><w:r><w:delText>deleted text</w:delText></w:r></w:del>
      <w:r><w:t>Final note</w:t></w:r>
    </w:p>
  </w:body>
</w:document>`
		data := makeTestDOCX(t, map[string]string{"word/document.xml": docXML})

		got := convertBytesToText(data, "plan.docx")
		want := "Project plan: launch moves to March 3.\nBudget\t12,000 USD\nApproved\nFinal note"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}

		// Uppercase extension should also be recognized.
		if gotUpper := convertBytesToText(data, "PLAN.DOCX"); gotUpper != want {
			t.Fatalf("uppercase extension got %q, want %q", gotUpper, want)
		}
	})

	t.Run("empty document returns placeholder", func(t *testing.T) {
		docXML := `<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p/></w:body>
</w:document>`
		data := makeTestDOCX(t, map[string]string{"word/document.xml": docXML})

		got := convertBytesToText(data, "empty.docx")
		if !strings.Contains(got, "no text content found") {
			t.Fatalf("got %q, want empty-content placeholder", got)
		}
	})

	t.Run("missing document xml returns extraction error placeholder", func(t *testing.T) {
		data := makeTestDOCX(t, map[string]string{"[Content_Types].xml": "<Types/>"})

		got := convertBytesToText(data, "broken.docx")
		if !strings.Contains(got, "failed to extract text") {
			t.Fatalf("got %q, want extraction error placeholder", got)
		}
	})

	t.Run("invalid zip returns extraction error placeholder", func(t *testing.T) {
		got := convertBytesToText([]byte("not a zip"), "corrupt.docx")
		if !strings.Contains(got, "failed to extract text") {
			t.Fatalf("got %q, want extraction error placeholder", got)
		}
	})
}
