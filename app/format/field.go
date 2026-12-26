//go:build windows || darwin

package format

import (
	"strings"
	"unicode"
)

// KebabCase converts a string from camelCase or PascalCase to kebab-case.
// (e.g. "camelCase" -> "camel-case")
func KebabCase(str string) string {
	var result strings.Builder

	chars := []rune(str)
	for i, char := range chars {
		if i > 0 {
			prevChar := chars[i-1]

			// Add hyphen before uppercase letters
			if unicode.IsUpper(char) &&
				(unicode.IsLower(prevChar) || unicode.IsDigit(prevChar) ||
					(i < len(chars)-1 && unicode.IsLower(chars[i+1]))) {
				result.WriteRune('-')
			}
		}
		result.WriteRune(unicode.ToLower(char))
	}

	return result.String()
}
