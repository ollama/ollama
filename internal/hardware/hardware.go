// Package hardware describes the machine Ollama runs on.
package hardware

import (
	"strings"
	"sync"
)

var model = sync.OnceValue(func() string { return clean(hardwareModel()) })

// Model returns the machine model identifier, such as "Mac17,6", or "" if
// unknown. Only macOS reports one.
func Model() string { return model() }

// clean trims s and returns "" unless it is printable ASCII, so it is safe to
// send in a header.
func clean(s string) string {
	s = strings.TrimSpace(s)
	if strings.ContainsFunc(s, func(r rune) bool { return r < ' ' || r > '~' }) {
		return ""
	}
	return s
}
