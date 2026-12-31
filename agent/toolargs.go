package agent

import (
	"encoding/json"
	"fmt"
	"math/big"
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
		// Whole numbers may also be written as 1.0 or 1e3.
		n, ok := parseWholeJSONNumber(v.String())
		if !ok {
			return 0, true, fmt.Errorf("%s must be a whole number", key)
		}
		return n, true, nil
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

// OptionalBoolArg reports false for missing or non-boolean values.
func OptionalBoolArg(args map[string]any, key string) (bool, bool) {
	value, ok := args[key].(bool)
	return value, ok
}

// parseWholeJSONNumber parses a JSON number (including forms like 3.0 or 1e3)
// into an int while bounding exponents before handing off to big.Rat.
func parseWholeJSONNumber(s string) (int, bool) {
	if n, err := strconv.Atoi(s); err == nil && !strings.HasPrefix(s, "+") {
		return n, true
	}
	if len(s) == 0 || (s[0] != '-' && (s[0] < '0' || s[0] > '9')) || strings.TrimSpace(s) != s || !json.Valid([]byte(s)) {
		return 0, false
	}
	if i := strings.IndexAny(s, "eE"); i >= 0 {
		if e, err := strconv.ParseInt(s[i+1:], 10, 64); err != nil || e < -30 || e > 30 {
			return 0, strings.Trim(strings.TrimPrefix(s[:i], "-"), "0.") == ""
		}
	}
	n, ok := new(big.Rat).SetString(s)
	if !ok || !n.IsInt() || !n.Num().IsInt64() {
		return 0, false
	}
	v := n.Num().Int64()
	return int(v), int64(int(v)) == v
}
