//go:build windows || darwin

package ui

import (
	"encoding/binary"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/ollama/ollama/app/store"
)

func utf16WithBOM(text string, order binary.ByteOrder, bom []byte) []byte {
	units := utf16.Encode([]rune(text))
	out := append([]byte(nil), bom...)
	for _, u := range units {
		var b [2]byte
		order.PutUint16(b[:], u)
		out = append(out, b[:]...)
	}
	return out
}

func TestConvertBytesToTextEncoding(t *testing.T) {
	tests := []struct {
		name     string
		filename string
		data     []byte
		want     string
	}{
		{
			name:     "utf-8 control",
			filename: "notes-utf8.txt",
			data:     []byte("Meeting moved to Friday at 10."),
			want:     "Meeting moved to Friday at 10.",
		},
		{
			name:     "utf-16 LE with BOM",
			filename: "notes-utf16.txt",
			data:     utf16WithBOM("Meeting moved to Friday at 10.", binary.LittleEndian, []byte{0xFF, 0xFE}),
			want:     "Meeting moved to Friday at 10.",
		},
		{
			name:     "utf-16 BE with BOM",
			filename: "notes-utf16be.txt",
			data:     utf16WithBOM("Meeting moved to Friday at 10.", binary.BigEndian, []byte{0xFE, 0xFF}),
			want:     "Meeting moved to Friday at 10.",
		},
		{
			name:     "windows-1252 csv",
			filename: "prices-1252.csv",
			data:     []byte("item,price\nCaf\xe9 au lait,3.50\n"),
			want:     "item,price\nCafé au lait,3.50\n",
		},
		{
			name:     "windows-1252 txt with undefined byte",
			filename: "notes-1252.txt",
			data:     []byte("Price: 3.50 \x81\n"),
			want:     "Price: 3.50 \uFFFD\n",
		},
		{
			name:     "known binary extension unchanged",
			filename: "image.png",
			data:     []byte{0x89, 'P', 'N', 'G'},
			want:     "[Binary file of type .png - 4 bytes]",
		},
		{
			name:     "binary data with NUL byte unchanged",
			filename: "data.bin",
			data:     []byte{0xFF, 0x00, 0xFE},
			want:     "[Binary file - 3 bytes - not valid UTF-8]",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := convertBytesToText(tt.data, tt.filename); got != tt.want {
				t.Errorf("convertBytesToText() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestBuildChatRequestNonUTF8TextAttachments(t *testing.T) {
	chat := &store.Chat{
		ID: "test-chat",
		Messages: []store.Message{{
			Role:    "user",
			Content: "Summarize the attached file.",
			Attachments: []store.File{
				{
					Filename: "prices-1252.csv",
					Data:     []byte("item,price\nCaf\xe9 au lait,3.50\n"),
				},
				{
					Filename: "notes-utf16.txt",
					Data:     utf16WithBOM("Meeting moved to Friday at 10.", binary.LittleEndian, []byte{0xFF, 0xFE}),
				},
				{
					Filename: "notes-utf8.txt",
					Data:     []byte("Meeting moved to Friday at 10."),
				},
			},
		}},
	}

	server := &Server{}
	req, err := server.buildChatRequest(chat, "test-model", nil, nil)
	if err != nil {
		t.Fatalf("buildChatRequest() error = %v", err)
	}
	if len(req.Messages) != 1 {
		t.Fatalf("buildChatRequest() messages = %d, want 1", len(req.Messages))
	}

	content := req.Messages[0].Content
	checks := []string{
		"item,price\nCafé au lait,3.50",
		"--- File: notes-utf16.txt ---\nMeeting moved to Friday at 10.\n--- End of notes-utf16.txt ---",
		"--- File: notes-utf8.txt ---\nMeeting moved to Friday at 10.\n--- End of notes-utf8.txt ---",
	}
	for _, check := range checks {
		if !strings.Contains(content, check) {
			t.Errorf("buildChatRequest() content = %q, want it to contain %q", content, check)
		}
	}
	if strings.Contains(content, "[Binary file") {
		t.Errorf("buildChatRequest() content = %q, should not contain binary placeholder", content)
	}
}
