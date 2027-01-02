package toolargs

import (
	"encoding/json"
	"strconv"
	"strings"
)

// Float64 returns n.Float64() and reports whether printing the float would
// preserve the decimal value. 5e-1 can become 0.5, but 1.99999999999999999
// must not become 2.
func Float64(n json.Number) (float64, bool) {
	f, err := n.Float64()
	if err != nil {
		return f, false
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if s == n.String() {
		return f, true
	}
	digits, power := decimalParts(n.String())
	d, p := decimalParts(s)
	return f, d == digits && p == power
}

// decimalParts gives 5e-1 and 0.50 the same digits and power of ten.
func decimalParts(s string) (string, int) {
	mantissa, exp, hasExp := strings.Cut(strings.ToLower(s), "e")
	whole, fraction, _ := strings.Cut(strings.TrimPrefix(mantissa, "-"), ".")
	digits := strings.TrimRight(whole+fraction, "0")
	if digits == "" {
		return "", 0
	}
	var power int
	if hasExp {
		power, _ = strconv.Atoi(exp)
	}
	return strings.TrimLeft(digits, "0"), power + len(whole) - len(digits)
}
