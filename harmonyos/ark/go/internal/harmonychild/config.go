//go:build harmonyos && harmony_ark

package harmonychild

import (
	"os"
	"path/filepath"
	"strconv"
)

type CoreOptions struct {
	Models  string
	Bind    string
	Browser bool
	Context string
	NoCloud bool
}

type Bind struct {
	PID     int
	Address string
}

func Setup(home, ca string, port int) {
	os.Setenv("HOME", home)
	os.Setenv("PATH", "/system/bin:/bin:/usr/bin")
	os.Setenv("OLLAMA_HOST", "127.0.0.1:"+strconv.Itoa(port))
	os.Setenv("OLLAMA_MODELS", filepath.Join(home, "models"))
	os.Setenv("OLLAMA_CONTEXT_LENGTH", "1024")
	os.Setenv("OLLAMA_NUM_PARALLEL", "2")
	os.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	if ca != "" {
		os.Setenv("SSL_CERT_DIR", ca)
		os.Setenv("LLAMA_OHOS_CA_DIRECTORY", ca)
	}
	path := filepath.Join(home, "inference-admission")
	if fi, err := os.Stat(path); err == nil && fi.IsDir() {
		os.Setenv("HARMONY_INFERENCE_ADMISSION_DIR", path)
	}
}
