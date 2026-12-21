//go:build !purego

package tokenizer

var (
	asciiClasses       = wordClasses(false)
	contractionClasses = wordClasses(true)
)

// classify writes one mask set per complete 64-byte window, 56 bytes
// apart. The caller passes a slice covering at most len(dst) windows.
//
//go:noescape
func classify(s string, table *[128]byte, dst *[8]wordMasks)
