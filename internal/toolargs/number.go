package toolargs

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
)

// Int returns the exact value of n if it is a whole number that fits in an int.
func Int(n json.Number) (int, bool) {
	s := n.String()
	if i, err := strconv.Atoi(s); err == nil {
		return i, true
	}
	if !json.Valid([]byte(s)) {
		return 0, false
	}
	d, ok := parseDecimal(s)
	// Trailing zeros have already been removed, so a negative power means
	// a fraction. Bound the padding before expanding a positive exponent.
	if !ok || d.power < 0 || d.power > 19-len(d.digits) {
		return 0, false
	}
	digits := d.digits + strings.Repeat("0", d.power)
	if d.negative {
		digits = "-" + digits
	}
	i, err := strconv.Atoi(digits)
	return i, err == nil
}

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
	original, ok := parseDecimal(n.String())
	printed, valid := parseDecimal(s)
	return f, ok && valid && original == printed
}

type decimal struct {
	digits   string
	power    int
	negative bool
}

// parseDecimal normalizes a JSON number so that 5e-1 and 0.50 compare equal.
func parseDecimal(s string) (decimal, bool) {
	s, negative := strings.CutPrefix(s, "-")
	mantissa, exp, hasExp := strings.Cut(strings.ToLower(s), "e")
	whole, fraction, _ := strings.Cut(mantissa, ".")
	digits := strings.TrimRight(whole+fraction, "0")
	if digits == "" {
		return decimal{digits: "0"}, true
	}
	power := len(whole) - len(digits)
	if hasExp {
		e, err := strconv.Atoi(exp)
		if err != nil || (e > 0 && power > math.MaxInt-e) || (e < 0 && power < math.MinInt-e) {
			return decimal{}, false
		}
		power += e
	}
	return decimal{digits: strings.TrimLeft(digits, "0"), power: power, negative: negative}, true
}
