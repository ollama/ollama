package parsers

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Decimal input with a point or exponent was parsed as binary64. Use that
// value, not the rational represented by its shortest decimal spelling.
func glimmerNumericValue(value any) (*big.Rat, bool) {
	switch n := value.(type) {
	case int:
		return big.NewRat(int64(n), 1), false
	case json.Number:
		if strings.ContainsAny(string(n), ".eE") {
			f, _ := n.Float64()
			return new(big.Rat).SetFloat64(f), true
		}
		v, _ := new(big.Rat).SetString(string(n))
		return v, false
	}
	return nil, false
}

func glimmerNumericCheck(k string, value, limit any) bool {
	v, _ := glimmerNumericValue(value)
	if v == nil {
		return true
	}
	n, floating := glimmerNumericValue(limit)
	if n == nil {
		return false
	}
	switch k {
	case "minimum":
		return v.Cmp(n) >= 0
	case "maximum":
		return v.Cmp(n) <= 0
	case "exclusiveMinimum":
		return v.Cmp(n) > 0
	case "exclusiveMaximum":
		return v.Cmp(n) < 0
	case "multipleOf":
		if n.Sign() == 0 {
			return false
		}
		if floating {
			x, _ := v.Float64()
			y, _ := n.Float64()
			q := x / y
			if !math.IsInf(q, 0) {
				return q == math.Trunc(q)
			}
		}
		return v.Quo(v, n).IsInt()
	}
	return true
}

func glimmerTypeMatches(v any, kind string) bool {
	switch n := v.(type) {
	case nil:
		return kind == "null"
	case bool:
		return kind == "boolean"
	case string:
		return kind == "string"
	case []any:
		return kind == "array"
	case *glimmerObject:
		return kind == "object"
	case int:
		return kind == "integer" || kind == "number"
	case json.Number:
		if kind == "number" {
			return true
		}
		if kind != "integer" {
			return false
		}
		if !strings.ContainsAny(string(n), ".eE") {
			return true
		}
		f, _ := n.Float64()
		return math.Trunc(f) == f
	}
	return false
}

// Canonical, typed comparison keys let uniqueItems run in one pass. Sort
// object keys only here; order still matters for validation and emission.
func (c *glimmerCoercion) comparisonKey(value any) string {
	var out strings.Builder
	var encode func(any)
	encode = func(v any) {
		if !c.spend(1) {
			return
		}
		switch x := v.(type) {
		case *glimmerObject:
			keys := slices.Clone(x.keys)
			slices.Sort(keys)
			out.WriteByte('{')
			for _, k := range keys {
				encode(k)
				encode(x.fields[k])
				if c.err != nil {
					return
				}
			}
			out.WriteByte('}')
		case []any:
			out.WriteByte('[')
			for _, a := range x {
				encode(a)
				if c.err != nil {
					return
				}
			}
			out.WriteByte(']')
		case nil:
			out.WriteByte('n')
		case bool:
			if x {
				out.WriteByte('t')
			} else {
				out.WriteByte('f')
			}
		case string:
			if c.spend(utf8.RuneCountInString(x) / 64) {
				out.WriteString(strconv.Quote(x))
			}
		default:
			n := fmt.Sprint(x)
			if strings.ContainsAny(n, ".eE") {
				f, _ := strconv.ParseFloat(n, 64)
				if f == 0 {
					n = "0"
				} else if math.Trunc(f) == f {
					n = strconv.FormatFloat(f, 'f', 0, 64)
				}
			}
			c.spend(len(n) / 64)
			out.WriteString(n)
			out.WriteByte(';')
		}
	}
	encode(value)
	return out.String()
}
