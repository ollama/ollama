package cmd

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestSpeechCut(t *testing.T) {
	long := strings.Repeat("This sentence is long enough to say. ", 3)
	longLF := strings.Repeat("This sentence is long enough to say.\n", 3)
	longCRLF := strings.Repeat("This sentence is long enough to say.\r\n", 3)
	for _, tc := range []struct {
		text string
		want int
	}{
		{"Too short to say yet. ", 0},
		{"Heading\n\nBody", 7},
		{"Heading\r\n\r\nBody", 7},
		{"Heading\r\n\nBody", 7},
		{"Heading\n\r\nBody", 7},
		{"Heading\r\n\r\n\r\nBody", 7},
		{"First\r\n\r\nSecond\r\n\r\nThird", len("First\r\n\r\nSecond")},
		{"Heading\r\nBody", 0},
		{"Heading\r\n\r", 0},
		{"\n\nBody", 0},
		{"\r\n\r\nBody", 0},
		{"\r\n\r\nShort sentence. ", 0},
		{"\r\n\nShort sentence. ", 0},
		{"\n\r\nShort sentence. ", 0},
		{long + "And then", len(long) - 1},
		{longLF + "And then", len(longLF) - 1},
		{longCRLF + "And then", len(longCRLF) - 2},
		{"no sentence end yet " + strings.Repeat("words ", 20), 0},
	} {
		if got := speechCut(tc.text); got != tc.want {
			t.Errorf("speechCut(%q) = %d, want %d", tc.text, got, tc.want)
		}
	}
}

// Speech starts once a few sentences arrive, before the input ends.
func TestSpeechPiecesStream(t *testing.T) {
	for _, tc := range []struct {
		name  string
		sep   string
		first string
	}{
		{"space", " ", "to say."},
		{"LF", "\n", "to say."},
		{"CRLF", "\r\n", "to say."},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, w := io.Pipe()
			defer r.Close()
			defer w.Close()

			pieces := speechPieces(t.Context(), r)
			go w.Write([]byte(strings.Repeat("This sentence is long enough to say."+tc.sep, 3) + "Unfinished"))
			select {
			case p := <-pieces:
				if !strings.HasSuffix(p, tc.first) {
					t.Errorf("first piece = %q", p)
				}
			case <-time.After(500 * time.Millisecond):
				t.Fatal("speech waited for the end of the input")
			}
			go func() {
				w.Write([]byte(" tail"))
				w.Close()
			}()
			var rest []string
			for p := range pieces {
				rest = append(rest, p)
			}
			if !slices.Equal(rest, []string{"Unfinished tail"}) {
				t.Errorf("rest = %q", rest)
			}
		})
	}
}

// Completed paragraphs are emitted before EOF regardless of line endings or
// how the paragraph separator is split across reader calls.
func TestSpeechPiecesParagraphStream(t *testing.T) {
	for _, tc := range []struct {
		name   string
		writes []string
		want   []string
	}{
		{"LF", []string{"Heading\n\nBody"}, []string{"Body"}},
		{"CRLF", []string{"Heading\r\n\r\nBody"}, []string{"Body"}},
		{"mixed CRLF+LF", []string{"Heading\r\n\nBody"}, []string{"Body"}},
		{"mixed LF+CRLF", []string{"Heading\n\r\nBody"}, []string{"Body"}},
		{"CRLF split after first CR", []string{"Heading\r", "\n\r\nBody"}, []string{"Body"}},
		{"CRLF split between pairs", []string{"Heading\r\n", "\r\nBody"}, []string{"Body"}},
		{"CRLF split before last LF", []string{"Heading\r\n\r", "\nBody"}, []string{"Body"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, w := io.Pipe()
			defer r.Close()
			defer w.Close()

			pieces := speechPieces(t.Context(), r)
			writeDone := make(chan error, 1)
			go func() {
				for _, chunk := range tc.writes {
					if _, err := io.WriteString(w, chunk); err != nil {
						writeDone <- err
						return
					}
				}
				writeDone <- nil
			}()

			select {
			case p := <-pieces:
				if p != "Heading" {
					t.Errorf("first piece = %q, want %q", p, "Heading")
				}
			case <-time.After(500 * time.Millisecond):
				t.Fatal("speech waited for the end of the input")
			}

			if err := <-writeDone; err != nil {
				t.Fatal(err)
			}
			w.Close()
			var rest []string
			for p := range pieces {
				rest = append(rest, p)
			}
			if !slices.Equal(rest, tc.want) {
				t.Errorf("rest = %q, want %q", rest, tc.want)
			}
		})
	}
}

// A leftover leading CRLF paragraph break in the pending buffer must not
// cause a short following sentence to be emitted before EOF.
func TestSpeechPiecesCRLFNoPrematureEmit(t *testing.T) {
	r, w := io.Pipe()
	defer r.Close()
	defer w.Close()

	pieces := speechPieces(t.Context(), r)
	if _, err := io.WriteString(w, "Heading\r\n\r\n"); err != nil {
		t.Fatal(err)
	}
	select {
	case p := <-pieces:
		if p != "Heading" {
			t.Fatalf("first piece = %q, want %q", p, "Heading")
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("heading not emitted before EOF")
	}

	if _, err := io.WriteString(w, "Short sentence. "); err != nil {
		t.Fatal(err)
	}
	select {
	case p := <-pieces:
		t.Fatalf("unexpected piece emitted before EOF: %q", p)
	case <-time.After(100 * time.Millisecond):
	}

	go func() {
		io.WriteString(w, "More")
		w.Close()
	}()
	var rest []string
	for p := range pieces {
		rest = append(rest, p)
	}
	if !slices.Equal(rest, []string{"Short sentence. More"}) {
		t.Errorf("rest = %q, want %q", rest, []string{"Short sentence. More"})
	}
}

func TestSpeechChunks(t *testing.T) {
	for _, tc := range []struct {
		text  string
		limit int
		want  []string
	}{
		{"Hello.", 100, []string{"Hello."}},
		{"One.\n\n Two.\r\n\r\nThree.", 100, []string{"One.", "Two.", "Three."}},
		{"One two. Three four. Five six.", 21, []string{"One two. Three four.", "Five six."}},
		{"one two three four", 10, []string{"one two", "three four"}},
		{"abcdefghijkl", 5, []string{"abcde", "fghij", "kl"}},
		{"ééééé", 2, []string{"éé", "éé", "é"}},
		{" \n\n ", 100, nil},
	} {
		if got := speechChunks(tc.text, tc.limit); !slices.Equal(got, tc.want) {
			t.Errorf("speechChunks(%q, %d) = %q, want %q", tc.text, tc.limit, got, tc.want)
		}
	}
}

func TestSynthesize(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Input, Voice string }
		if r.URL.Path != "/v1/audio/speech" || json.NewDecoder(r.Body).Decode(&req) != nil || req.Input == "" || req.Voice != "Toby" {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"input is required"}}`))
			return
		}
		wav := make([]byte, 48)
		binary.LittleEndian.PutUint32(wav[4:], 0xffffffff)
		binary.LittleEndian.PutUint32(wav[40:], 0xffffffff)
		copy(wav[44:], []byte{1, 0, 2, 0})
		w.Write(wav)
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)

	wav, err := synthesize(t.Context(), "phonon", "Toby", "hello")
	if err != nil || binary.LittleEndian.Uint32(wav[4:]) != 40 || binary.LittleEndian.Uint32(wav[40:]) != 4 {
		t.Fatalf("WAV lengths not recorded: %x, %v", wav, err)
	}
	if _, err := synthesize(t.Context(), "phonon", "Toby", ""); err == nil || err.Error() != "input is required" {
		t.Fatalf("server error lost: %v", err)
	}
}
