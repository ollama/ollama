//go:build !harmonyos

package llm

import "errors"

func IsQwen4X90(string, []string) bool { return false }
func HasQwen4X90Runner() bool          { return false }

func NewQwen4X90(string, []string, int) (LlamaServer, error) {
	return nil, errors.New("Qwen4 X90 is unavailable on this platform")
}
