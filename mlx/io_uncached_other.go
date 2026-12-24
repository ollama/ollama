//go:build !darwin

package mlx

import "iter"

// LoadUncached uses the native loader on platforms without this implementation.
func LoadUncached(path string) iter.Seq2[string, *Array] {
	return Load(path)
}
