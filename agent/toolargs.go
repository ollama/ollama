package agent

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// RequiredStringArg returns the string argument at key. A missing, non-string,
// or whitespace-only value is an error. The value is not trimmed.
func RequiredStringArg(args map[string]any, key string) (string, error) {
	value, ok := args[key].(string)
	if !ok || strings.TrimSpace(value) == "" {
		return "", fmt.Errorf("%s parameter is required", key)
	}
	return value, nil
}

// OptionalIntArg accepts whole JSON numbers and numeric strings. A malformed supplied value is an error.
func OptionalIntArg(args map[string]any, key string) (int, bool, error) {
	value, ok := args[key]
	if !ok {
		return 0, false, nil
	}
	switch v := value.(type) {
	case int:
		return v, true, nil
	case int64:
		return int(v), true, nil
	case json.Number:
		if n, ok := wholeJSONNumber(v); ok {
			return n, true, nil
		}
		return 0, true, fmt.Errorf("%s must be a whole number", key)
	case float64:
		if v != float64(int(v)) {
			return 0, true, fmt.Errorf("%s must be a whole number", key)
		}
		return int(v), true, nil
	case string:
		v = strings.TrimSpace(v)
		if v == "" {
			return 0, false, nil
		}
		n, err := strconv.Atoi(v)
		if err != nil {
			return 0, true, fmt.Errorf("%s must be a whole number", key)
		}
		return n, true, nil
	default:
		return 0, true, fmt.Errorf("%s must be a whole number", key)
	}
}

// wholeJSONNumber handles decimals and exponents without rounding or expanding
// an unbounded exponent into a large allocation.
func wholeJSONNumber(number json.Number) (int, bool) {
	text := number.String()
	if n, err := strconv.Atoi(text); err == nil {
		return n, true
	}
	if !json.Valid([]byte(text)) {
		return 0, false
	}
	sign := ""
	if strings.HasPrefix(text, "-") {
		sign, text = "-", text[1:]
	}
	exponent := "0"
	if i := strings.IndexAny(text, "eE"); i >= 0 {
		text, exponent = text[:i], text[i+1:]
	}
	whole, fraction, _ := strings.Cut(text, ".")
	digits := strings.TrimLeft(whole+fraction, "0")
	if digits == "" {
		return 0, true
	}
	significant := strings.TrimRight(digits, "0")
	exp, err := strconv.ParseInt(exponent, 10, 64)
	if err != nil {
		return 0, false
	}
	// Every trailing zero cancels one fractional decimal place.
	places := int64(len(fraction) - (len(digits) - len(significant)))
	if exp < places {
		return 0, false
	}
	// The ordered signed difference is nonnegative; unsigned arithmetic
	// avoids overflow even for an exponent near the int64 boundary.
	zeros := uint64(exp) - uint64(places)
	if zeros > 19 || uint64(len(significant))+zeros > 19 {
		return 0, false
	}
	n, err := strconv.Atoi(sign + significant + strings.Repeat("0", int(zeros)))
	return n, err == nil
}

// OptionalBoolArg reports false for missing or non-boolean values.
func OptionalBoolArg(args map[string]any, key string) (bool, bool) {
	value, ok := args[key].(bool)
	return value, ok
}
