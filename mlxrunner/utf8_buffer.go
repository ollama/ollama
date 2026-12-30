package mlxrunner

import "unicode/utf8"

// validUTF8PrefixLen returns the length of data up to any incomplete UTF-8
// sequence at its end. Invalid bytes count as complete.
func validUTF8PrefixLen(data []byte) int {
	i := 0
	prefix := 0
	for i < len(data) {
		r, size := utf8.DecodeRune(data[i:])
		if r == utf8.RuneError && size == 1 {
			if !utf8.FullRune(data[i:]) {
				break
			}

			// Invalid UTF-8 byte; consume one byte to guarantee forward progress.
			i++
			prefix = i
			continue
		}

		i += size
		prefix = i
	}

	return prefix
}
