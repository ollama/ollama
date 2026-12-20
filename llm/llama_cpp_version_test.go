package llm

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// Muse Glimmer image encoding needs BF16 matmul accumulation on GPU vision
// backends; otherwise non-finite embeddings produce repeated tokens and
// invalid model output. llama.cpp shipped that fix in b13514.
func TestLlamaCppPinnedVersionIncludesMuseGlimmerVisionFix(t *testing.T) {
	const minimum = 13514

	tagBytes, err := os.ReadFile(filepath.Join("..", "LLAMA_CPP_VERSION"))
	if err != nil {
		t.Fatal(err)
	}
	tag := strings.TrimSpace(string(tagBytes))
	if !strings.HasPrefix(tag, "b") {
		t.Fatalf("unexpected llama.cpp tag %q", tag)
	}
	build, err := strconv.Atoi(strings.TrimPrefix(tag, "b"))
	if err != nil {
		t.Fatalf("unexpected llama.cpp tag %q: %v", tag, err)
	}
	if build < minimum {
		t.Fatalf("llama.cpp %s lacks Muse Glimmer BF16 vision accumulation (requires b%d or newer)", tag, minimum)
	}
}
