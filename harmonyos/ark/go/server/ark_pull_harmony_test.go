//go:build harmonyos && harmony_ark

package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestArkRejectsUnsupportedPullBeforeDownload(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, name := range []string{"qwen3.5:9b", "qwen4:latest", "qwen4:35b-fp8", "other/qwen4:35b"} {
		err := PullModel(t.Context(), name, "", &registryOptions{}, func(api.ProgressResponse) {
			t.Fatal("unsupported model reached the download path")
		})
		if err == nil || !strings.Contains(err.Error(), "supports only qwen4:35b") {
			t.Errorf("unsupported pull %q returned %v", name, err)
		}
	}
}
