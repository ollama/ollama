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
		if n, err := v.Int64(); err == nil && int64(int(n)) == n {
			return int(n), true, nil
		}
		// Bound exponents before big.Rat expands 10^|e| in memory.
		s := v.String()
		if strings.TrimSpace(s) != s || !json.Valid([]byte(s)) {
			return 0, true, fmt.Errorf("%s must be a whole number", key)
		}
		if mantissa, exp, ok := strings.Cut(strings.ToLower(s), "e"); ok {
			if e, err := strconv.ParseInt(exp, 10, 64); err != nil || e < -308 || e > 308 {
				if strings.Trim(strings.TrimPrefix(mantissa, "-"), "0.") == "" {
					return 0, true, nil
				}
				return 0, true, fmt.Errorf("%s must be a whole number", key)
			}
		}
		n, ok := new(big.Rat).SetString(s)
		if !ok || !n.IsInt() || !n.Num().IsInt64() {
			return 0, true, fmt.Errorf("%s must be a whole number", key)
		}
		if i := n.Num().Int64(); int64(int(i)) == i {
			return int(i), true, nil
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

// OptionalBoolArg reports false for missing or non-boolean values.
func OptionalBoolArg(args map[string]any, key string) (bool, bool) {
	value, ok := args[key].(bool)
	return value, ok
}
