//go:build windows || darwin

package ui

import "testing"

func TestConvertBytesToText(t *testing.T) {
	for _, tt := range []struct {
		name, filename, data, want string
	}{
		{"UTF-8", "notes.txt", "Café ☕", "Café ☕"},
		{"UTF-16 LE", "notes.txt", "\xff\xfeH\x00i\x00=\xd8\x00\xde", "Hi😀"},
		{"UTF-16 BE", "notes.txt", "\xfe\xff\x00H\x00i", "Hi"},
		{"Windows-1252 CSV", "prices.CSV", "item,price\r\nCaf\xe9 au lait,3.50", "item,price\r\nCafé au lait,3.50"},
		{"Windows-1252 text", "notes.txt", "\x9310\x80\x94", "“10€”"},
		{"binary extension", "data.zip", "\xff\xfeH\x00", "[Binary file of type .zip - 4 bytes]"},
		{"unknown extension", "data.bin", "\x80", "[Binary file - 1 bytes - not valid UTF-8]"},
		{"binary data", "data.txt", "\x80\x00", "[Binary file - 2 bytes - not valid UTF-8]"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := convertBytesToText([]byte(tt.data), tt.filename); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}
