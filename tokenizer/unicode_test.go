package tokenizer

import (
	"os"
	"os/exec"
	"testing"
	"unicode"
)

// A Go or tokenizers upgrade can change properties for characters that
// never occur in our example prompts. Check every scalar against the regex
// engine used by the reference tokenizer, including unassigned characters.
func TestUnicodeWordClasses(t *testing.T) {
	if os.Getenv("VERIFY_TOKENIZERS") == "" {
		t.Skip("requires Hugging Face tokenizers")
	}
	const script = `
import sys
from tokenizers import Regex, pre_tokenizers

splits = [pre_tokenizers.Split(Regex(p + "+"), behavior="removed", invert=True) for p in sys.argv[1:]]
flags = bytearray(0x110000)
for start in range(0, len(flags), 65536):
    text = "".join(chr(i) for i in range(start, start + 65536) if not 0xd800 <= i <= 0xdfff)
    for bit, split in enumerate(splits):
        for match, _ in split.pre_tokenize_str(text):
            for char in match:
                flags[ord(char)] |= 1 << bit
sys.stdout.buffer.write(flags)
`
	// One pattern for each bit of runeFlags, in definition order.
	cmd := exec.CommandContext(t.Context(), "python3", "-c", script,
		`\p{L}`, `\p{M}`, `[\p{Lu}\p{Lt}]`, `\p{Ll}`, `\p{N}`,
		`[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}]`, `[\p{P}\p{S}]`, `\s`)
	cmd.Stderr = os.Stderr
	want, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	if len(want) != unicode.MaxRune+1 {
		t.Fatalf("unexpected reference length %d", len(want))
	}
	for r, flags := range want {
		if got := properties(rune(r)); got != runeFlags(flags) {
			t.Fatalf("word flags for %U = %08b, reference %08b", r, got, flags)
		}
	}
}
